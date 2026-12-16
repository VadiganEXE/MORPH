"""Greedy equation-cover representations for 2-D and 3-D weight tensors.

An equation owns a modular hyperplane of scattered coordinates and generates
its values from a low-degree multivariate polynomial. The forward path contracts
those equations against grouped input moments; it never reconstructs a dense
weight tensor. Unexplained values remain in a sparse residual.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import time
from typing import Callable, Iterable

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _powers(ndim: int, degree: int) -> tuple[tuple[int, ...], ...]:
    return tuple(
        p for p in itertools.product(range(degree + 1), repeat=ndim)
        if sum(p) <= degree
    )


def _coordinates(shape: tuple[int, ...], *, device: torch.device, dtype: torch.dtype) -> Tensor:
    axes = [torch.arange(n, device=device, dtype=dtype) for n in shape]
    mesh = torch.meshgrid(*axes, indexing="ij")
    cols = []
    for axis, n in zip(mesh, shape):
        cols.append(torch.zeros_like(axis) if n == 1 else (2.0 * axis / (n - 1) - 1.0))
    return torch.stack(cols, dim=-1).reshape(-1, len(shape))


def _support_mask(
    shape: tuple[int, ...],
    support_coefficients: tuple[int, ...],
    modulus: int,
    residue: int,
    *,
    device: torch.device,
) -> Tensor:
    flat = torch.arange(math.prod(shape), device=device, dtype=torch.long)
    key = torch.zeros_like(flat)
    for axis, (size, coefficient) in enumerate(zip(shape, support_coefficients)):
        stride = math.prod(shape[axis + 1:])
        coordinate = (flat // stride) % size
        key += coefficient * coordinate
    return key.remainder(modulus) == residue


def _integer_coordinates(shape: tuple[int, ...], *, device: torch.device) -> Tensor:
    axes = [torch.arange(n, device=device, dtype=torch.long) for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, len(shape))


def _design(coords: Tensor, powers: tuple[tuple[int, ...], ...]) -> Tensor:
    return torch.stack(
        [torch.prod(coords.pow(torch.tensor(p, device=coords.device, dtype=coords.dtype)), dim=-1)
         for p in powers],
        dim=-1,
    )


def _patterns(ndim: int, modulus: int) -> tuple[tuple[int, ...], ...]:
    # Small, interpretable modular coordinate equations. Coefficients are
    # normalized by requiring the first nonzero coefficient to be one.
    candidates: set[tuple[int, ...]] = set()
    for axis in range(ndim):
        v = [0] * ndim
        v[axis] = 1
        candidates.add(tuple(v))
    for values in itertools.product(range(modulus), repeat=ndim):
        if not any(values):
            continue
        first = next(v for v in values if v)
        if first == 1:
            candidates.add(tuple(values))
    # Bound search cost while retaining axes, diagonals, and mixed slopes.
    preferred = sorted(candidates, key=lambda v: (sum(x != 0 for x in v), v))
    return tuple(preferred[: min(len(preferred), 12)])


@dataclass(frozen=True)
class Equation:
    modulus: int
    support_coefficients: tuple[int, ...]
    residue: int
    powers: tuple[tuple[int, ...], ...]
    coefficients: Tensor


@dataclass(frozen=True)
class EquationCoverReport:
    original_values: int
    equation_count: int
    equation_parameters: int
    residual_values: int
    residual_fraction: float
    represented_fraction: float
    candidate_count: int
    fit_seconds: float
    original_bytes: int
    runtime_buffer_bytes: int
    equation_metadata_bytes: int
    represented_bytes: int
    storage_ratio: float


class _Equation(nn.Module):
    def __init__(
        self,
        shape: tuple[int, ...],
        equation: Equation,
        input_powers: tuple[tuple[int, ...], ...],
        out_powers: tuple[tuple[int, ...], ...],
        dtype: torch.dtype,
    ):
        super().__init__()
        self.modulus = equation.modulus
        self.support_coefficients = equation.support_coefficients
        self.residue = equation.residue
        self.register_buffer(
            "coefficients", equation.coefficients.to(dtype=dtype).contiguous()
        )



class EquationCoverLinear(nn.Module):
    """Direct evaluator for a 2-D matrix or [out, in_y, in_z] weight cube."""

    def __init__(
        self,
        shape: tuple[int, ...],
        equations: Iterable[Equation],
        residual_indices: Tensor,
        residual_values: Tensor,
        *,
        dtype: torch.dtype,
        residual_dense: Tensor | None = None,
    ):
        super().__init__()
        if len(shape) not in (2, 3):
            raise ValueError("weight must be a matrix or a 3-D [out, in_y, in_z] cube")
        self.weight_shape = tuple(shape)
        self.in_features = math.prod(shape[1:])
        self.out_features = shape[0]
        equation_list = list(equations)
        powers = equation_list[0].powers if equation_list else ()
        input_powers = tuple(sorted({p[1:] for p in powers}))
        out_powers = tuple(sorted({(p[0],) for p in powers}))
        input_shape = shape[1:]
        input_coords = _coordinates(input_shape, device=torch.device("cpu"), dtype=dtype)
        out_coords = _coordinates((shape[0],), device=torch.device("cpu"), dtype=dtype)
        input_features = (
            _design(input_coords, input_powers)
            if input_powers else torch.empty((self.in_features, 0), dtype=dtype)
        )
        out_basis = (
            _design(out_coords, out_powers)
            if out_powers else torch.empty((self.out_features, 0), dtype=dtype)
        )
        self.register_buffer("input_features", input_features)

        input_integer = (
            _integer_coordinates(input_shape, device=torch.device("cpu")).to(torch.int32)
            if equation_list else torch.empty((0, len(input_shape)), dtype=torch.int32)
        )
        out_integer = (
            torch.arange(shape[0], dtype=torch.int32)
            if equation_list else torch.empty((0,), dtype=torch.int32)
        )
        self.equations = nn.ModuleList([nn.Identity() for _ in equation_list])
        self._equation_metadata = tuple(
            (e.modulus, e.support_coefficients, e.residue, e.powers)
            for e in equation_list
        )

        families = list(dict.fromkeys(
            (e.modulus, e.support_coefficients) for e in equation_list
        ))
        if equation_list:
            max_modulus = max(modulus for modulus, _ in families)
            family_input_keys = []
            for family_index, (modulus, support_coefficients) in enumerate(families):
                key = torch.zeros(self.in_features, dtype=torch.int32)
                for axis, coefficient in enumerate(support_coefficients[1:]):
                    key += coefficient * input_integer[:, axis]
                key.remainder_(modulus)
                family_input_keys.append(key + family_index * max_modulus)
            input_keys_flat = torch.cat(family_input_keys)

            coefficient_values = torch.stack([
                equation.coefficients.to(dtype=dtype)
                for equation in equation_list
            ]).contiguous()
            powers = equation_list[0].powers
            term_out_indices = torch.tensor(
                [out_powers.index((power[0],)) for power in powers],
                dtype=torch.long,
            )
            term_in_indices = torch.tensor(
                [input_powers.index(power[1:]) for power in powers],
                dtype=torch.long,
            )
            feature_count = input_features.shape[1]
            effective = torch.zeros(
                (len(families), max_modulus, feature_count, shape[0]),
                dtype=dtype,
            )
            key_axis = torch.arange(max_modulus, dtype=torch.int32)

            for family_index, (modulus, support_coefficients) in enumerate(families):
                coefficients_by_residue = torch.zeros(
                    (modulus, len(powers)), dtype=dtype
                )
                for equation_index, equation in enumerate(equation_list):
                    if (
                        equation.modulus == modulus
                        and equation.support_coefficients == support_coefficients
                    ):
                        coefficients_by_residue[equation.residue] = coefficient_values[equation_index]

                row_keys = (
                    support_coefficients[0] * out_integer
                ).remainder(modulus)
                residue_indices = (
                    row_keys[:, None] + key_axis[None, :modulus]
                ).remainder(modulus)
                selected_coefficients = coefficients_by_residue.index_select(
                    0, residue_indices.reshape(-1).to(torch.long)
                ).reshape(shape[0], modulus, len(powers))
                output_terms = out_basis.index_select(1, term_out_indices)
                contributions = selected_coefficients * output_terms[:, None, :]
                family_effective = torch.zeros(
                    (shape[0], modulus, feature_count), dtype=dtype
                )
                term_indices = term_in_indices.view(1, 1, -1).expand(
                    shape[0], modulus, -1
                )
                family_effective.scatter_add_(2, term_indices, contributions)
                effective[family_index, :modulus] = family_effective.permute(1, 2, 0)

            self.register_buffer("input_keys_flat", input_keys_flat.contiguous())
            self.register_buffer("coefficient_values", coefficient_values)
            self.register_buffer(
                "effective_weight",
                effective.reshape(
                    len(families) * max_modulus * feature_count, shape[0]
                ).contiguous(),
            )
            self.moment_bucket_count = len(families) * max_modulus
            self.moment_family_count = len(families)
            self.moment_max_modulus = max_modulus
            self.moment_feature_count = feature_count
        else:
            self.register_buffer("input_keys_flat", torch.empty((0,), dtype=torch.int32))
            self.register_buffer("coefficient_values", torch.empty((0, 0), dtype=dtype))
            self.register_buffer("effective_weight", torch.empty((0, shape[0]), dtype=dtype))
            self.moment_bucket_count = 0
            self.moment_family_count = 0
            self.moment_max_modulus = 0
            self.moment_feature_count = input_features.shape[1]

        indices = residual_indices.to(dtype=torch.long)
        index_dtype = torch.int32 if math.prod(shape) <= 2**31 - 1 else torch.int64
        self.register_buffer("residual_out", indices[:, 0].to(dtype=index_dtype).contiguous())
        flat_input = torch.zeros(indices.shape[0], dtype=torch.long)
        stride = 1
        for axis in range(len(shape) - 1, 0, -1):
            flat_input += indices[:, axis] * stride
            stride *= shape[axis]
        self.register_buffer("residual_in", flat_input.to(dtype=index_dtype).contiguous())
        self.register_buffer("residual_values", residual_values.to(dtype=dtype).contiguous())
        dense_buffer = residual_dense.to(dtype=dtype).contiguous() if residual_dense is not None else torch.empty((0,), dtype=dtype)
        self.register_buffer("residual_dense", dense_buffer)
        self._equation_metadata = tuple(
            (e.modulus, e.support_coefficients, e.residue, e.powers)
            for e in equation_list
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected {self.in_features} input features, got {x.shape[-1]}")
        original_shape = x.shape[:-1]
        flat = x.reshape(-1, self.in_features)
        work_dtype = torch.float32 if flat.dtype in (torch.float16, torch.bfloat16) else flat.dtype
        work = flat.to(dtype=work_dtype)
        out = work.new_zeros((work.shape[0], self.out_features))
        if self.effective_weight.numel():
            batch = work.shape[0]
            input_features = self.input_features.to(dtype=work_dtype)
            weighted_features = work.unsqueeze(-1) * input_features.unsqueeze(0)
            sources = weighted_features.unsqueeze(1).expand(
                batch, self.moment_family_count, self.in_features,
                self.moment_feature_count,
            ).reshape(
                batch, self.moment_family_count * self.in_features,
                self.moment_feature_count,
            )
            scatter_indices = self.input_keys_flat.view(1, -1, 1).expand(
                batch, -1, self.moment_feature_count
            )
            moments = work.new_zeros((
                batch, self.moment_bucket_count, self.moment_feature_count
            ))
            moments.scatter_add_(1, scatter_indices, sources)
            out = out + moments.reshape(batch, -1) @ self.effective_weight.to(dtype=work_dtype)
        if self.residual_dense.numel():
            out = out + F.linear(work, self.residual_dense.reshape(self.out_features, self.in_features).to(dtype=work_dtype))
        elif self.residual_values.numel():
            contributions = work.index_select(1, self.residual_in) * self.residual_values.to(dtype=work_dtype)
            out.index_add_(1, self.residual_out, contributions)
        return out.to(dtype=flat.dtype).reshape(*original_shape, self.out_features)

    def dense_weight(self) -> Tensor:
        """Validation-only reconstruction; never called by forward."""
        if self.residual_dense.numel():
            result = self.residual_dense.clone()
        else:
            result = self.residual_values.new_zeros(self.weight_shape)
            if self.residual_values.numel():
                result[tuple(self._residual_coordinates().T)] = self.residual_values
        first_powers = self._equation_metadata[0][3] if self._equation_metadata else ()
        input_powers = tuple(sorted({p[1:] for p in first_powers}))
        out_powers = tuple(sorted({(p[0],) for p in first_powers}))
        for equation_index, metadata in enumerate(self._equation_metadata):
            modulus, support_coefficients, residue, powers = metadata
            result += _equation_dense(
                self.weight_shape, modulus, support_coefficients,
                residue, powers, self.coefficient_values[equation_index],
                device=result.device, dtype=result.dtype,
            )
        return result

    def _residual_coordinates(self) -> Tensor:
        coords = [self.residual_out]
        remaining = self.residual_in.clone()
        dims = self.weight_shape[1:]
        strides = []
        product = 1
        for n in reversed(dims):
            strides.insert(0, product)
            product *= n
        for stride, size in zip(strides, dims):
            coords.append(torch.div(remaining, stride, rounding_mode="floor") % size)
        return torch.stack(coords, dim=1)

def _equation_dense(
    shape: tuple[int, ...], modulus: int, support_coefficients: tuple[int, ...],
    residue: int, powers: tuple[tuple[int, ...], ...], coefficients: Tensor,
    *, device: torch.device, dtype: torch.dtype,
) -> Tensor:
    mask = _support_mask(
        shape, support_coefficients, modulus, residue, device=device
    )
    dense = torch.zeros(math.prod(shape), device=device, dtype=dtype)
    if all(not any(power) for power in powers):
        dense[mask] = coefficients[0].to(device=device, dtype=dtype)
    else:
        coords = _coordinates(shape, device=device, dtype=dtype)
        values = _design(coords, powers) @ coefficients.to(device=device, dtype=dtype)
        dense[mask] = values[mask]
    return dense.reshape(shape)


def _least_trimmed_lstsq(design: Tensor, target: Tensor, trim_fraction: float = 0.15) -> Tensor:
    """Fit a small equation basis while trimming sparse high-magnitude outliers."""
    coefficients = torch.linalg.lstsq(design, target).solution
    for _ in range(6):
        errors = (target - design @ coefficients).abs()
        cutoff = torch.quantile(errors, 1.0 - trim_fraction)
        keep = errors <= cutoff
        if int(torch.count_nonzero(keep)) < design.shape[1]:
            break
        updated = torch.linalg.lstsq(design[keep], target[keep]).solution
        if torch.allclose(updated, coefficients, rtol=1e-8, atol=1e-10):
            coefficients = updated
            break
        coefficients = updated
    return coefficients


def _candidate_equations(
    residual: Tensor,
    *,
    degree: int,
    moduli: tuple[int, ...],
    patterns: dict[int, tuple[tuple[int, ...], ...]],
) -> tuple[list[tuple[Equation, Tensor, float, float, int, float]], int]:
    shape = tuple(residual.shape)
    device = residual.device
    coords = _coordinates(shape, device=device, dtype=torch.float64) if degree else None
    powers = _powers(len(shape), degree)
    flat_residual = residual.reshape(-1)
    candidates: list[tuple[Equation, Tensor, float, float, int, float]] = []
    scored = 0
    flat_index = torch.arange(residual.numel(), device=device, dtype=torch.long)
    # Hash-split coordinates instead of using flat-index parity. A simple
    # parity split aliases with modular supports such as (row + column) % 16
    # and can make the held-out half have a different distribution.
    split_hash = flat_index.clone()
    split_hash = split_hash ^ (split_hash >> 16)
    split_hash = split_hash * 0x45D9F3B
    split_hash = split_hash ^ (split_hash >> 16)
    split_hash = split_hash * 0x45D9F3B
    split_hash = split_hash ^ (split_hash >> 16)
    train_parity = (split_hash & 1) == 0
    for modulus in moduli:
        for support_coefficients in patterns[modulus]:
            keys = torch.zeros_like(flat_index)
            for axis, (size, coefficient) in enumerate(zip(shape, support_coefficients)):
                stride = math.prod(shape[axis + 1:])
                keys += coefficient * ((flat_index // stride) % size)
            keys.remainder_(modulus)
            for residue in range(modulus):
                mask = keys == residue
                train_mask = mask & train_parity
                validation_mask = mask & ~train_parity
                count = int(mask.sum())
                train_count = int(train_mask.sum())
                validation_count = int(validation_mask.sum())
                if min(train_count, validation_count) < len(powers):
                    continue
                scored += 1
                target_train = flat_residual[train_mask].to(torch.float64)
                target_validation = flat_residual[validation_mask].to(torch.float64)
                target_all = flat_residual[mask].to(torch.float64)
                try:
                    if degree == 0:
                        coefficients_train = target_train.median().reshape(1)
                        prediction_validation = coefficients_train.expand_as(target_validation)
                        coefficients_full = target_all.median().reshape(1)
                    else:
                        design_train = _design(coords[train_mask], powers)
                        coefficients_train = _least_trimmed_lstsq(
                            design_train, target_train
                        )
                        design_validation = _design(coords[validation_mask], powers)
                        prediction_validation = design_validation @ coefficients_train
                        design_all = _design(coords[mask], powers)
                        coefficients_full = _least_trimmed_lstsq(
                            design_all, target_all
                        )
                except RuntimeError:
                    continue

                # Median fitting minimizes L1 loss; score it with the same
                # robust objective rather than squared error, which can reject
                # a valid small component when sparse outliers dominate energy.
                before_sse = torch.sum(target_validation.abs())
                after_sse = torch.sum((target_validation - prediction_validation).abs())
                reduction = float(before_sse - after_sse)
                r2 = reduction / max(float(before_sse), 1e-30)
                equation = Equation(
                    modulus, support_coefficients, residue, powers,
                    coefficients_full.to(dtype=residual.dtype).detach().cpu(),
                )
                dense = _equation_dense(
                    shape, modulus, support_coefficients, residue, powers,
                    equation.coefficients, device=device, dtype=residual.dtype,
                )
                full_prediction = dense.reshape(-1)[mask].to(torch.float64)
                full_before = torch.sum(target_all.abs())
                full_after = torch.sum((target_all - full_prediction).abs())
                full_reduction = float(full_before - full_after)
                if full_reduction > 0.0:
                    candidates.append((
                        equation, dense, reduction, r2, validation_count, full_reduction
                    ))
    return candidates, scored

def _joint_refit_equations(
    weight: Tensor,
    equations: list[Equation],
    *,
    trim_fraction: float = 0.10,
    robust_iterations: int = 5,
) -> tuple[list[Equation], Tensor]:
    """Jointly refit overlapping equation bases with least-trimmed squares."""
    if not equations:
        return equations, weight.clone()
    shape = tuple(weight.shape)
    device = weight.device
    coordinates = _coordinates(shape, device=device, dtype=torch.float64)
    flat_index = torch.arange(weight.numel(), device=device, dtype=torch.long)
    design_columns = []
    parameter_counts = []
    for equation in equations:
        basis = _design(coordinates, equation.powers)
        keys = torch.zeros_like(flat_index)
        for axis, (size, coefficient) in enumerate(zip(shape, equation.support_coefficients)):
            stride = math.prod(shape[axis + 1:])
            keys += coefficient * ((flat_index // stride) % size)
        mask = (keys.remainder(equation.modulus) == equation.residue).to(torch.float64)
        design_columns.append(basis * mask[:, None])
        parameter_counts.append(len(equation.powers))
    design = torch.cat(design_columns, dim=1)
    target = weight.reshape(-1).to(torch.float64)

    coefficients = torch.linalg.lstsq(design, target).solution
    for _ in range(robust_iterations):
        residual = (target - design @ coefficients).abs()
        cutoff = torch.quantile(residual, 1.0 - trim_fraction)
        keep = residual <= cutoff
        if int(torch.count_nonzero(keep)) < design.shape[1]:
            break
        coefficients = torch.linalg.lstsq(
            design[keep], target[keep]
        ).solution

    rounded = coefficients.to(dtype=weight.dtype).to(torch.float64)
    residual = (target - design @ rounded).reshape(shape).to(dtype=weight.dtype)
    refitted = []
    offset = 0
    for equation, parameter_count in zip(equations, parameter_counts):
        values = rounded[offset:offset + parameter_count].to(dtype=weight.dtype)
        refitted.append(Equation(
            equation.modulus,
            equation.support_coefficients,
            equation.residue,
            equation.powers,
            values.detach().cpu(),
        ))
        offset += parameter_count
    return refitted, residual


def fit_equation_cover(
    weight: Tensor,
    *,
    degree: int = 2,
    moduli: tuple[int, ...] = (2, 3, 5),
    max_equations: int = 100,
    target_residual_fraction: float = 0.05,
    min_candidate_r2: float = 0.0005,
    min_family_equations: int | None = None,
    residual_zero_tolerance: float | None = None,
    target_explained_energy: float | None = None,
    progress_callback: Callable[[dict[str, float | int], Tensor, list[Equation]], None] | None = None,
) -> tuple[EquationCoverLinear, EquationCoverReport]:
    """Greedily cover exact representable coordinate patterns, leaving a sparse residual.

    Candidate equations are multivariate polynomials restricted to modular
    hyperplanes. Each candidate is least-squares fitted to the current residual
    on its support. The best useful contribution is subtracted, then discovery
    repeats on the updated residual. Supports may overlap: equations are
    additive contributions, not coordinate replacement rules. The final
    residual contains the original values minus all equation contributions.
    A local R-squared threshold rejects weak fits to random noise.
    """
    if weight.ndim not in (2, 3) or not weight.is_floating_point():
        raise ValueError("weight must be a floating-point matrix or 3-D cube")
    if degree < 0 or max_equations < 1:
        raise ValueError("degree must be non-negative and max_equations positive")
    if not 0.0 <= target_residual_fraction <= 1.0:
        raise ValueError("target_residual_fraction must be between zero and one")
    if not 0.0 <= min_candidate_r2 <= 1.0:
        raise ValueError("min_candidate_r2 must be between zero and one")
    if min_family_equations is not None and min_family_equations < 1:
        raise ValueError("min_family_equations must be positive")
    if residual_zero_tolerance is not None and residual_zero_tolerance < 0.0:
        raise ValueError("residual_zero_tolerance must be non-negative")
    if target_explained_energy is not None and not 0.0 <= target_explained_energy <= 1.0:
        raise ValueError("target_explained_energy must be between zero and one")
    if not moduli or any(p < 2 for p in moduli):
        raise ValueError("moduli must contain integers >= 2")

    started = time.perf_counter()
    original = weight.detach().to(device="cpu").contiguous()
    residual = original.clone()
    if residual_zero_tolerance is None:
        residual_zero_tolerance = 2.0 * torch.finfo(original.dtype).eps * float(original.abs().max())
    shape = tuple(original.shape)
    patterns = {p: _patterns(weight.ndim, p) for p in moduli}
    equations: list[Equation] = []
    candidate_count = 0
    active_families: set[tuple[int, tuple[int, ...]]] = set()
    current_family: tuple[int, tuple[int, ...]] | None = None
    selected_support_residues: set[tuple[int, tuple[int, ...], int]] = set()
    target_nnz = math.floor(original.numel() * target_residual_fraction)
    original_energy = float(original.to(torch.float64).square().sum())
    original_l2 = math.sqrt(max(original_energy, 1e-300))

    def current_explained_energy() -> float:
        residual_energy = float(residual.to(torch.float64).square().sum())
        return max(0.0, min(1.0, 1.0 - residual_energy / max(original_energy, 1e-300)))

    for _ in range(max_equations):
        if target_explained_energy is not None:
            if current_explained_energy() >= target_explained_energy:
                break
        elif int(torch.count_nonzero(residual)) <= target_nnz:
            break
        candidates, scored = _candidate_equations(
            residual, degree=degree, moduli=moduli, patterns=patterns
        )
        candidate_count += scored
        if not candidates:
            break
        # Validate a support family collectively across its residues. Requiring
        # every residue to pass independently rejects overlapping families:
        # interference from the other families can make individual residues
        # weak even when the aggregate held-out signal is strong.
        family_candidates: dict[tuple[int, tuple[int, ...]], list[tuple[Equation, Tensor, float, float, int, float]]] = {}
        for candidate in candidates:
            if candidate[2] <= 0.0 or candidate[3] <= 0.0:
                continue
            family = (candidate[0].modulus, candidate[0].support_coefficients)
            family_candidates.setdefault(family, []).append(candidate)

        if current_family is not None:
            eligible_families = {current_family}
        else:
            eligible_families = set(active_families)
            for family, family_items in family_candidates.items():
                aggregate_reduction = sum(item[2] for item in family_items)
                aggregate_baseline = sum(
                    item[2] / max(item[3], 1e-30) for item in family_items
                )
                aggregate_r2 = aggregate_reduction / max(aggregate_baseline, 1e-30)
                total_parameters = sum(
                    item[0].coefficients.numel() for item in family_items
                )
                total_validation = sum(item[4] for item in family_items)
                complexity_threshold = (
                    4.0 * total_parameters / max(total_validation, 1)
                )
                if aggregate_r2 >= max(min_candidate_r2, complexity_threshold):
                    eligible_families.add(family)

        if not eligible_families:
            break
        # Once a family is validated across many residues, admit its remaining
        # positive held-out improvements even when an individual residue is
        # weak. Each support/residue is selected at most once, so noise cannot
        # be repeatedly peeled from the same location.
        useful = [
            candidate for candidate in candidates
            if (candidate[0].modulus, candidate[0].support_coefficients) in eligible_families
            and (candidate[0].modulus, candidate[0].support_coefficients, candidate[0].residue)
            not in selected_support_residues
        ]
        if not useful:
            break
        # Unactivated families must pass held-out validation. Once a family
        # has been validated across many residues, use full-support residual
        # reduction for its remaining residues; this recovers weak components
        # whose individual holdout score is noisy.
        equation, dense, reduction, r2, support_count, full_reduction = max(
            useful,
            key=lambda item: (
                item[5] if (item[0].modulus, item[0].support_coefficients) in active_families
                else item[2]
            ) / max(item[0].coefficients.numel(), 1),
        )
        family = (equation.modulus, equation.support_coefficients)
        if current_family is None:
            current_family = family
        active_families.add(family)
        selected_support_residues.add((equation.modulus, equation.support_coefficients, equation.residue))
        next_residual = residual - dense
        if float(next_residual.abs().sum()) >= float(residual.abs().sum()):
            break
        equations.append(equation)
        # Remove only floating-point cancellation noise introduced by
        # subtracting fitted coefficients. Real residuals above this
        # scale-relative threshold remain untouched and are stored verbatim.
        next_residual.masked_fill_(next_residual.abs() <= residual_zero_tolerance, 0)
        residual = next_residual
        family_residue_count = sum(
            1 for m, support, _ in selected_support_residues
            if (m, support) == family
        )
        if family_residue_count >= equation.modulus:
            equations, residual = _joint_refit_equations(original, equations)
            residual.masked_fill_(residual.abs() <= residual_zero_tolerance, 0)
            current_family = None

        if progress_callback is not None:
            residual_energy = float(residual.to(torch.float64).square().sum())
            progress_callback(
                {
                    "equation_count": len(equations),
                    "equation_parameters": sum(e.coefficients.numel() for e in equations),
                    "candidate_count": candidate_count,
                    "residual_nonzero_fraction": float(torch.count_nonzero(residual)) / max(original.numel(), 1),
                    "represented_position_fraction": 1.0 - float(torch.count_nonzero(residual)) / max(original.numel(), 1),
                    "residual_l2_fraction": math.sqrt(max(residual_energy, 0.0)) / original_l2,
                    "explained_energy_fraction": current_explained_energy(),
                },
                residual.clone(),
                list(equations),
            )

    if equations:
        # Greedy subtraction discovers support families, but interleaving
        # overlapping families can bias individual coefficients. Refit all
        # selected equation bases jointly before storing the residual.
        equations, residual = _joint_refit_equations(original, equations)
        residual.masked_fill_(residual.abs() <= residual_zero_tolerance, 0)

    nz = torch.nonzero(residual, as_tuple=False)
    values = residual[tuple(nz.T)] if nz.numel() else residual.new_empty((0,))
    residual_count = int(values.numel())
    sparse_break_even = weight.element_size() / (2 * (4 if original.numel() <= 2**31 - 1 else 8) + weight.element_size())
    dense_fallback = residual if residual_count > math.floor(original.numel() * sparse_break_even) else None
    if dense_fallback is not None:
        nz = torch.empty((0, weight.ndim), dtype=torch.long)
        values = residual.new_empty((0,))
    model = EquationCoverLinear(
        shape, equations, nz, values, dtype=weight.dtype,
        residual_dense=dense_fallback,
    )
    equation_parameters = model.coefficient_values.numel()
    seen_storages: set[tuple[int, int]] = set()
    runtime_buffer_bytes = 0
    for tensor in model.buffers():
        storage = tensor.untyped_storage()
        key = (storage.data_ptr(), storage.nbytes())
        if key not in seen_storages:
            seen_storages.add(key)
            runtime_buffer_bytes += storage.nbytes()
    # Serialize support-family metadata once, residues once per equation,
    # and the shared polynomial exponent table once for the whole operator.
    unique_families = {
        (equation.modulus, equation.support_coefficients)
        for equation in equations
    }
    shared_powers = equations[0].powers if equations else ()
    equation_metadata_bytes = (
        sum(8 * (1 + len(support)) for _, support in unique_families)
        + 8 * len(equations)
        + 8 * (len(shared_powers) + sum(len(power) for power in shared_powers))
    )
    original_bytes = weight.numel() * weight.element_size()
    represented_bytes = runtime_buffer_bytes + equation_metadata_bytes
    report = EquationCoverReport(
        original_values=weight.numel(),
        equation_count=len(equations),
        equation_parameters=equation_parameters,
        residual_values=residual_count,
        residual_fraction=residual_count / max(weight.numel(), 1),
        represented_fraction=1.0 - residual_count / max(weight.numel(), 1),
        candidate_count=candidate_count,
        fit_seconds=time.perf_counter() - started,
        original_bytes=original_bytes,
        runtime_buffer_bytes=runtime_buffer_bytes,
        equation_metadata_bytes=equation_metadata_bytes,
        represented_bytes=represented_bytes,
        storage_ratio=original_bytes / max(represented_bytes, 1),
    )
    return model.to(device=weight.device, dtype=weight.dtype), report
