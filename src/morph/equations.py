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
from typing import Iterable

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
        matrix = torch.zeros((len(out_powers), len(input_powers)), dtype=dtype)
        for power, value in zip(equation.powers, equation.coefficients):
            matrix[out_powers.index((power[0],)), input_powers.index(power[1:])] += value.to(dtype)
        self.register_buffer("coefficient_matrix", matrix.contiguous())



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
        # Equations from the primary and residual passes may use different
        # polynomial degrees. Build one shared moment basis from their union.
        powers = tuple(sorted({power for equation in equation_list for power in equation.powers}))
        input_powers = tuple(sorted({p[1:] for p in powers}))
        out_powers = tuple(sorted({(p[0],) for p in powers}))
        input_shape = shape[1:]
        input_coords = _coordinates(input_shape, device=torch.device("cpu"), dtype=dtype)
        out_coords = _coordinates((shape[0],), device=torch.device("cpu"), dtype=dtype)
        self.register_buffer(
            "input_features",
            _design(input_coords, input_powers) if input_powers else torch.empty((self.in_features, 0), dtype=dtype),
        )
        self.register_buffer(
            "out_basis",
            _design(out_coords, out_powers) if out_powers else torch.empty((self.out_features, 0), dtype=dtype),
        )
        if equation_list:
            self.register_buffer("input_integer", _integer_coordinates(input_shape, device=torch.device("cpu")))
            self.register_buffer("out_integer", torch.arange(shape[0], dtype=torch.long))
        else:
            self.register_buffer("input_integer", torch.empty((0, len(input_shape)), dtype=torch.long))
            self.register_buffer("out_integer", torch.empty((0,), dtype=torch.long))
        self.equations = nn.ModuleList([
            _Equation(shape, e, input_powers, out_powers, dtype) for e in equation_list
        ])

        indices = residual_indices.to(dtype=torch.long)
        self.register_buffer("residual_out", indices[:, 0].contiguous())
        flat_input = torch.zeros(indices.shape[0], dtype=torch.long)
        stride = 1
        for axis in range(len(shape) - 1, 0, -1):
            flat_input += indices[:, axis] * stride
            stride *= shape[axis]
        self.register_buffer("residual_in", flat_input.contiguous())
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
        groups: dict[tuple[int, tuple[int, ...]], list[_Equation]] = {}
        for equation in self.equations:
            key = (equation.modulus, equation.support_coefficients)
            groups.setdefault(key, []).append(equation)
        for (modulus, support_coefficients), group in groups.items():
            input_key = torch.zeros(self.input_integer.shape[0], device=flat.device, dtype=torch.long)
            for axis, coefficient in enumerate(support_coefficients[1:]):
                input_key += coefficient * self.input_integer[:, axis]
            input_key.remainder_(modulus)
            moments = work.new_zeros((work.shape[0], modulus, self.input_features.shape[1]))
            weighted_features = work.unsqueeze(-1) * self.input_features.to(dtype=work_dtype).unsqueeze(0)
            moments.index_add_(1, input_key, weighted_features)

            output_basis = self.out_basis.to(dtype=work_dtype)
            for equation in group:
                output_key = (
                    equation.residue - support_coefficients[0] * self.out_integer
                ).remainder(modulus)
                selected = moments.index_select(1, output_key)
                out = out + torch.einsum(
                    "bom,am,oa->bo", selected,
                    equation.coefficient_matrix.to(dtype=work_dtype),
                    output_basis,
                )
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
        all_powers = tuple(sorted({power for metadata in self._equation_metadata for power in metadata[3]}))
        input_powers = tuple(sorted({p[1:] for p in all_powers}))
        out_powers = tuple(sorted({(p[0],) for p in all_powers}))
        for module, metadata in zip(self.equations, self._equation_metadata):
            modulus, support_coefficients, residue, powers = metadata
            coefficients = torch.stack([
                module.coefficient_matrix[out_powers.index((power[0],)), input_powers.index(power[1:])]
                for power in powers
            ])
            result += _equation_dense(
                self.weight_shape, modulus, support_coefficients,
                residue, powers, coefficients,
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


def _candidate_equations(
    residual: Tensor,
    *,
    degree: int,
    moduli: tuple[int, ...],
    patterns: dict[int, tuple[tuple[int, ...], ...]],
) -> tuple[list[tuple[Equation, Tensor, float]], int]:
    shape = tuple(residual.shape)
    device = residual.device
    coords = _coordinates(shape, device=device, dtype=torch.float64) if degree else None
    powers = _powers(len(shape), degree)
    flat_residual = residual.reshape(-1)
    candidates: list[tuple[Equation, Tensor, float]] = []
    scored = 0
    flat_index = torch.arange(residual.numel(), device=device, dtype=torch.long)
    for modulus in moduli:
        for support_coefficients in patterns[modulus]:
            keys = torch.zeros_like(flat_index)
            for axis, (size, coefficient) in enumerate(zip(shape, support_coefficients)):
                stride = math.prod(shape[axis + 1:])
                keys += coefficient * ((flat_index // stride) % size)
            keys.remainder_(modulus)
            for residue in range(modulus):
                mask = keys == residue
                count = int(mask.sum())
                if count < len(powers):
                    continue
                scored += 1
                target = flat_residual[mask]
                try:
                    if degree == 0:
                        coefficients = target.to(dtype=torch.float64).mean().reshape(1)
                    else:
                        design = _design(coords[mask], powers)
                        coefficients = torch.linalg.lstsq(
                            design, target.to(dtype=torch.float64)
                        ).solution
                except RuntimeError:
                    continue
                equation = Equation(
                    modulus, support_coefficients, residue, powers,
                    coefficients.to(dtype=residual.dtype).detach().cpu(),
                )
                dense = _equation_dense(
                    shape, modulus, support_coefficients, residue, powers,
                    equation.coefficients, device=device, dtype=residual.dtype,
                )
                # Score the reduction in residual squared error, not only
                # bitwise-equal entries. Approximation error is never discarded:
                # it remains in the residual and is added during inference.
                prediction = dense.reshape(-1)[mask]
                before_error = torch.sum(target.to(torch.float64).square())
                after_error = torch.sum((target.to(torch.float64) - prediction.to(torch.float64)).square())
                improvement = float((before_error - after_error).item())
                if not math.isfinite(improvement) or improvement <= 1e-18:
                    continue
                candidates.append((equation, dense, improvement))
    return candidates, scored


def fit_equation_cover(
    weight: Tensor,
    *,
    degree: int = 2,
    moduli: tuple[int, ...] = (2, 3, 5),
    max_equations: int = 100,
    target_residual_fraction: float = 0.05,
    residual_degree: int | None = None,
    residual_moduli: tuple[int, ...] | None = None,
    residual_max_equations: int | None = None,
) -> tuple[EquationCoverLinear, EquationCoverReport]:
    """Discover equations in two explicit stages.

    Stage one searches the original tensor. Stage two starts a fresh search
    over the stage-one residual, using an independently configurable equation
    family. The final residual is retained exactly and contributes at runtime.
    The second pass defaults to degree+1 so it can explain structure left by
    the first, less expressive family.
    """
    if weight.ndim not in (2, 3) or not weight.is_floating_point():
        raise ValueError("weight must be a floating-point matrix or 3-D cube")
    if degree < 0 or max_equations < 1:
        raise ValueError("degree must be non-negative and max_equations positive")
    if residual_degree is not None and residual_degree < 0:
        raise ValueError("residual_degree must be non-negative")
    if residual_max_equations is not None and residual_max_equations < 0:
        raise ValueError("residual_max_equations must be non-negative")
    if not 0.0 <= target_residual_fraction <= 1.0:
        raise ValueError("target_residual_fraction must be between zero and one")
    if not moduli or any(p < 2 for p in moduli):
        raise ValueError("moduli must contain integers >= 2")
    second_moduli = residual_moduli if residual_moduli is not None else moduli
    if not second_moduli or any(p < 2 for p in second_moduli):
        raise ValueError("residual_moduli must contain integers >= 2")

    started = time.perf_counter()
    original = weight.detach().to(device="cpu").contiguous()
    residual = original.clone()
    shape = tuple(original.shape)
    equations: list[Equation] = []
    candidate_count = 0
    target_nnz = math.floor(original.numel() * target_residual_fraction)

    def search_stage(
        source: Tensor,
        stage_degree: int,
        stage_moduli: tuple[int, ...],
        stage_limit: int,
    ) -> Tensor:
        nonlocal candidate_count
        stage_residual = source
        stage_patterns = {p: _patterns(weight.ndim, p) for p in stage_moduli}
        for _ in range(stage_limit):
            if int(torch.count_nonzero(stage_residual)) <= target_nnz:
                break
            candidates, scored = _candidate_equations(
                stage_residual,
                degree=stage_degree,
                moduli=stage_moduli,
                patterns=stage_patterns,
            )
            candidate_count += scored
            if not candidates:
                break
            # Score by exact residual entries explained per coefficient and
            # metadata cost; candidate generation is repeated after each pick.
            best = max(
                candidates,
                key=lambda item: item[2] / max(item[0].coefficients.numel() + len(item[0].support_coefficients) + 2, 1),
            )
            equation, contribution, _ = best
            next_residual = stage_residual - contribution
            old_energy = float(stage_residual.to(torch.float64).square().sum())
            new_energy = float(next_residual.to(torch.float64).square().sum())
            if not math.isfinite(new_energy) or new_energy >= old_energy - max(old_energy, 1.0) * 1e-14:
                break
            equations.append(equation)
            stage_residual = next_residual
        return stage_residual

    # Pass 1: normal equation discovery against the original tensor.
    residual = search_stage(residual, degree, moduli, max_equations)

    # Pass 2: a new candidate search whose input is ONLY the first pass residual.
    # This is intentionally not a continuation of the first candidate ranking.
    second_degree = residual_degree if residual_degree is not None else degree + 1
    second_limit = residual_max_equations if residual_max_equations is not None else max_equations
    if second_limit:
        residual = search_stage(residual, second_degree, tuple(second_moduli), second_limit)

    nz = torch.nonzero(residual, as_tuple=False)
    values = residual[tuple(nz.T)] if nz.numel() else residual.new_empty((0,))
    residual_count = int(values.numel())
    sparse_break_even = weight.element_size() / (16 + weight.element_size())
    dense_fallback = residual if residual_count > math.floor(original.numel() * sparse_break_even) else None
    if dense_fallback is not None:
        nz = torch.empty((0, weight.ndim), dtype=torch.long)
        values = residual.new_empty((0,))
    model = EquationCoverLinear(
        shape, equations, nz, values, dtype=weight.dtype,
        residual_dense=dense_fallback,
    )
    equation_parameters = sum(module.coefficient_matrix.numel() for module in model.equations)
    seen_storages: set[tuple[int, int]] = set()
    runtime_buffer_bytes = 0
    for tensor in model.buffers():
        storage = tensor.untyped_storage()
        key = (storage.data_ptr(), storage.nbytes())
        if key not in seen_storages:
            seen_storages.add(key)
            runtime_buffer_bytes += storage.nbytes()
    equation_metadata_bytes = sum(
        8 * (
            len(e.support_coefficients) + 2
            + sum(len(power) for power in e.powers)
        )
        for e in equations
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
