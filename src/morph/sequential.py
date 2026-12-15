"""Greedy sequential fitting with independently selected equation families.

Each stage is fitted to the current residual, not to the original tensor.
All fitting and residual arithmetic use float64 on CPU. Stored stage tensors
remain float64 so later residuals are not contaminated by FP16 rounding.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .coordinate import EquationTableLinear, decompose_equation_table
from .kron import KroneckerLinear, decompose_kronecker


@dataclass(frozen=True)
class StageReport:
    index: int
    method: str
    parameters: int
    relative_residual_before: float
    relative_residual_after: float
    fit_seconds: float
    candidates_generated: int
    candidates_evaluated: int
    candidate_fit_failures: int


@dataclass(frozen=True)
class SequentialReport:
    original_parameters: int
    equation_parameters: int
    residual_parameters: int
    bias_parameters: int
    relative_reconstruction_error: float
    stages: tuple[StageReport, ...]
    fit_seconds: float
    candidates_generated: int
    candidates_evaluated: int
    candidates_rejected: int
    candidate_fit_failures: int

    @property
    def total_parameters(self) -> int:
        return self.equation_parameters + self.residual_parameters + self.bias_parameters

    @property
    def parameter_ratio(self) -> float:
        return self.original_parameters / max(self.total_parameters, 1)


class SequentialEquationLinear(nn.Module):
    """Sum independently fitted equation layers plus an optional dense residual."""

    def __init__(self, stages: list[nn.Module], residual: Tensor, bias: Tensor | None = None):
        super().__init__()
        # Keep FP64 for offline fitting only. Runtime factors and accumulation
        # use FP32; a zero residual becomes None and is never scanned in forward.
        self.stages = nn.ModuleList([stage.to(dtype=torch.float32) for stage in stages])
        residual = residual.detach().contiguous()
        has_residual = bool(torch.count_nonzero(residual).item())
        self.register_buffer("residual", residual if has_residual else None)
        self.register_buffer("bias", None if bias is None else bias.detach().to(dtype=torch.float32).contiguous())
        self.in_features = residual.shape[1]
        self.out_features = residual.shape[0]

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected last dimension {self.in_features}, got {x.shape[-1]}")
        work = x.to(dtype=torch.float32)
        out = torch.zeros((*x.shape[:-1], self.out_features), device=x.device, dtype=torch.float32)
        for stage in self.stages:
            out.add_(stage(work))
        if self.residual is not None:
            residual_input = x.to(dtype=self.residual.dtype)
            residual_output = F.linear(residual_input, self.residual)
            out.add_(residual_output.to(dtype=torch.float32))
        if self.bias is not None:
            out.add_(self.bias)
        return out.to(dtype=x.dtype)

    def represented_weight(self) -> Tensor:
        result = torch.zeros((self.out_features, self.in_features), dtype=torch.float64, device="cpu")
        for stage in self.stages:
            result = result + stage.dense_weight().to(device="cpu", dtype=torch.float64)
        if self.residual is not None:
            result = result + self.residual.to(device="cpu", dtype=torch.float64)
        return result


def _factor_pairs(n: int) -> list[tuple[int, int]]:
    # Factor order matters: (a, b) and (b, a) induce different Kronecker
    # rearrangements even though both products equal n.
    return [(a, n // a) for a in range(2, n + 1) if n % a == 0]


def _candidate_fits(
    weight: Tensor, max_degree: int, max_kron_terms: int,
    counters: dict[str, int],
):
    """Yield polynomial candidates and every Kronecker rank prefix.

    One SVD per factor layout produces up to max_kron_terms distinct candidates.
    Rank prefixes avoid repeating the same expensive SVD for ranks 1..K.
    """
    rows, cols = weight.shape
    for dout in range(max_degree + 1):
        for din in range(max_degree + 1):
            counters["generated"] += 1
            try:
                layer, _ = decompose_equation_table(
                    weight, degree_out=dout, degree_in=din
                )
                layer = layer.to(device=weight.device, dtype=torch.float64)
                yield f"equation_table(dout={dout},din={din})", layer
            except (RuntimeError, ValueError):
                counters["fit_failures"] += 1

    for out_a, out_b in _factor_pairs(rows):
        for in_a, in_b in _factor_pairs(cols):
            counters["generated"] += max_kron_terms
            try:
                full, _ = decompose_kronecker(
                    weight, (out_a, out_b), (in_a, in_b),
                    max_relative_error=0.0, max_terms=max_kron_terms,
                )
                full = full.to(device=weight.device, dtype=torch.float64)
                for rank in range(1, full.A.shape[0] + 1):
                    layer = KroneckerLinear(full.A[:rank].contiguous(), full.B[:rank].contiguous())
                    yield f"kronecker(out={out_a}x{out_b},in={in_a}x{in_b},rank={rank})", layer
                counters["fit_failures"] += max(0, max_kron_terms - full.A.shape[0])
            except (RuntimeError, ValueError):
                counters["fit_failures"] += max_kron_terms


def decompose_sequential(
    weight: Tensor,
    *,
    max_stages: int = 3,
    max_degree: int = 4,
    max_kron_terms: int = 4,
    min_relative_improvement: float = 1e-4,
    target_relative_error: float = 0.0,
    keep_dense_residual: bool = True,
    bias: Tensor | None = None,
) -> tuple[SequentialEquationLinear, SequentialReport]:
    """Fit a fresh best equation to each successive residual.

    Selection maximizes residual-energy reduction per added parameter, subject
    to each stage using fewer parameters than the current residual matrix.
    Candidate equation families and parameters are re-searched at every stage.
    """
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("weight must be a floating-point 2-D matrix")
    if max_stages < 0 or max_degree < 0 or max_kron_terms < 1:
        raise ValueError("max_stages/max_degree must be non-negative and max_kron_terms positive")
    if not 0 <= min_relative_improvement < 1 or not 0 <= target_relative_error < 1:
        raise ValueError("error thresholds must be in [0, 1)")
    if bias is not None and bias.shape != (weight.shape[0],):
        raise ValueError("bias must have shape [out_features]")

    started = time.perf_counter()
    original_dtype = weight.dtype
    target = weight.detach().to(device="cpu", dtype=torch.float64)
    residual = target.clone()
    initial_norm = torch.linalg.vector_norm(target).clamp_min(1e-30)
    stages: list[nn.Module] = []
    reports: list[StageReport] = []
    equation_parameters = 0
    total_generated = 0
    total_evaluated = 0
    total_rejected = 0
    total_fit_failures = 0

    for index in range(max_stages):
        before = float(torch.linalg.vector_norm(residual) / initial_norm)
        if before <= target_relative_error:
            break
        best = None
        best_gain_per_parameter = 0.0
        fit_started = time.perf_counter()
        counters = {"generated": 0, "fit_failures": 0}
        evaluated_this_stage = 0
        for method, layer in _candidate_fits(residual, max_degree, max_kron_terms, counters):
            params = sum(t.numel() for t in layer.buffers()) + sum(
                p.numel() for p in layer.parameters()
            )
            if params <= 0 or params >= residual.numel():
                continue
            evaluated_this_stage += 1
            represented = layer.dense_weight().to(device="cpu", dtype=torch.float64)
            candidate_residual = residual - represented
            after_norm = torch.linalg.vector_norm(candidate_residual)
            reduction = max(0.0, float((torch.linalg.vector_norm(residual) - after_norm) /
                                       initial_norm))
            gain_per_parameter = reduction / params
            if gain_per_parameter > best_gain_per_parameter:
                best_gain_per_parameter = gain_per_parameter
                best = (method, layer, params, candidate_residual, float(after_norm / initial_norm))
        fit_seconds = time.perf_counter() - fit_started
        total_generated += counters["generated"]
        total_evaluated += evaluated_this_stage
        total_fit_failures += counters["fit_failures"]
        selected_count = int(best is not None and before - best[4] >= min_relative_improvement)
        total_rejected += evaluated_this_stage - selected_count
        if best is None:
            reports.append(StageReport(
                index, "no_candidate", 0, before, before, fit_seconds,
                counters["generated"], evaluated_this_stage, counters["fit_failures"],
            ))
            break
        method, layer, params, next_residual, after = best
        if before - after < min_relative_improvement:
            reports.append(StageReport(
                index, "below_minimum_improvement", 0, before, before, fit_seconds,
                counters["generated"], evaluated_this_stage, counters["fit_failures"],
            ))
            break
        stages.append(layer)
        reports.append(StageReport(
            index, method, params, before, after, fit_seconds,
            counters["generated"], evaluated_this_stage, counters["fit_failures"],
        ))
        equation_parameters += params
        residual = next_residual
        if after <= target_relative_error:
            break

    final_residual = residual if keep_dense_residual else torch.zeros_like(residual)
    if not keep_dense_residual and torch.linalg.vector_norm(residual) / initial_norm > target_relative_error:
        raise ValueError("final residual exceeds target_relative_error and keep_dense_residual=False")

    model = SequentialEquationLinear(stages, final_residual, bias=bias)
    reconstructed = model.represented_weight()
    error = float(torch.linalg.vector_norm(target - reconstructed) / initial_norm)
    residual_parameters = final_residual.numel() if model.residual is not None else 0
    original_parameters = weight.numel() + (bias.numel() if bias is not None else 0)
    report = SequentialReport(
        original_parameters=original_parameters,
        equation_parameters=equation_parameters,
        residual_parameters=residual_parameters,
        bias_parameters=0 if bias is None else bias.numel(),
        relative_reconstruction_error=error,
        stages=tuple(reports),
        fit_seconds=time.perf_counter() - started,
        candidates_generated=total_generated,
        candidates_evaluated=total_evaluated,
        candidates_rejected=total_rejected,
        candidate_fit_failures=total_fit_failures,
    )
    # Preserve compact storage dtype for the residual GEMM.
    if model.residual is not None:
        model.residual = model.residual.to(dtype=original_dtype)
    return model, report
