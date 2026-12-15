"""Weight-specific symbolic regression over separable coordinate expressions.

Each selected term is c * f_out(i) * f_in(j). Forward contracts each
term with the input directly; it never reconstructs the dense matrix.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class SymbolicTerm:
    out_kind: str
    out_parameter: float
    in_kind: str
    in_parameter: float
    coefficient: float


@dataclass(frozen=True)
class SymbolicReport:
    original_parameters: int
    equation_parameters: int
    residual_parameters: int
    terms: int
    relative_error: float
    fit_seconds: float
    candidates_scored: int


def _basis(n: int, device: torch.device) -> tuple[Tensor, list[tuple[str, float]]]:
    x = torch.linspace(-1.0, 1.0, n, dtype=torch.float64, device=device)
    columns: list[Tensor] = []
    specs: list[tuple[str, float]] = []
    def add(kind: str, parameter: float, value: Tensor) -> None:
        value = value - value.mean()
        norm = torch.linalg.vector_norm(value)
        if norm > 1e-12:
            columns.append(value / norm)
            specs.append((kind, parameter))
    add("constant", 0.0, torch.ones_like(x))
    for degree in range(1, 9):
        add("chebyshev", float(degree), torch.cos(degree * torch.acos(x.clamp(-1, 1))))
    for frequency in (1, 2, 3, 4, 6, 8, 12, 16):
        add("sin", float(frequency), torch.sin(math.pi * frequency * x))
        add("cos", float(frequency), torch.cos(math.pi * frequency * x))
    for rate in (-4, -2, -1, 1, 2, 4):
        add("exp", float(rate), torch.exp(rate * x))
        add("reciprocal", float(rate), 1.0 / (1.0 + (rate * x).abs()))
    return torch.stack(columns, dim=1), specs


def _evaluate(spec: tuple[str, float], n: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    kind, p = spec
    x = torch.linspace(-1.0, 1.0, n, device=device, dtype=dtype)
    if kind == "constant":
        y = torch.ones_like(x)
    elif kind == "chebyshev":
        y = torch.cos(int(p) * torch.acos(x.clamp(-1, 1)))
    elif kind == "sin":
        y = torch.sin(math.pi * p * x)
    elif kind == "cos":
        y = torch.cos(math.pi * p * x)
    elif kind == "exp":
        y = torch.exp(p * x)
    elif kind == "reciprocal":
        y = 1.0 / (1.0 + (p * x).abs())
    else:
        raise ValueError(f"unknown symbolic basis {kind}")
    y = y - y.mean()
    return y / torch.linalg.vector_norm(y).clamp_min(1e-30)


class SymbolicRegressionLinear(nn.Module):
    def __init__(self, out_basis: Tensor, in_basis: Tensor, coefficients: Tensor,
                 residual: Tensor | None = None, bias: Tensor | None = None):
        super().__init__()
        if out_basis.ndim != 2 or in_basis.ndim != 2:
            raise ValueError("bases must be matrices")
        if coefficients.shape != (out_basis.shape[1], in_basis.shape[1]):
            raise ValueError("coefficient matrix does not match bases")
        self.register_buffer("out_basis", out_basis.contiguous())
        self.register_buffer("in_basis", in_basis.contiguous())
        self.register_buffer("coefficients", coefficients.contiguous())
        self.register_buffer("residual", residual.contiguous() if residual is not None else None)
        self.register_buffer("bias", bias.contiguous() if bias is not None else None)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_basis.shape[0]:
            raise ValueError(f"expected {self.in_basis.shape[0]} input features")
        projected = x @ self.in_basis
        y = (projected @ self.coefficients.T) @ self.out_basis.T
        if self.residual is not None:
            y = y + torch.nn.functional.linear(x, self.residual)
        return y if self.bias is None else y + self.bias

    def equation_forward(self, x: Tensor) -> Tensor:
        """Equation-only path, useful for measuring residual contribution."""
        return ((x @ self.in_basis) @ self.coefficients.T) @ self.out_basis.T


def symbolic_regression(
    weight: Tensor, *, max_terms: int = 32, residual: bool = True,
    min_relative_improvement: float = 1e-5, bias: Tensor | None = None,
) -> tuple[SymbolicRegressionLinear, SymbolicReport]:
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("weight must be a floating-point matrix")
    if max_terms < 1:
        raise ValueError("max_terms must be positive")
    started = time.perf_counter()
    device = weight.device
    work = weight.detach().to(device="cpu", dtype=torch.float64)
    out_basis, out_specs = _basis(work.shape[0], work.device)
    in_basis, in_specs = _basis(work.shape[1], work.device)
    residual_work = work.clone()
    initial_norm = torch.linalg.vector_norm(work).clamp_min(1e-30)
    terms: list[tuple[int, int, float]] = []
    candidates = 0

    # Every candidate is a newly fitted equation c*f(i)*g(j), scored against
    # the current residual. Greedy subtraction makes later searches residual-specific.
    for _ in range(max_terms):
        corr = out_basis.T @ residual_work @ in_basis
        candidates += corr.numel()
        flat = corr.abs().argmax()
        oi = int(flat // corr.shape[1])
        ii = int(flat % corr.shape[1])
        coefficient = float(corr[oi, ii])
        improvement = abs(coefficient) / float(initial_norm)
        if improvement < min_relative_improvement:
            break
        terms.append((oi, ii, coefficient))
        residual_work -= coefficient * torch.outer(out_basis[:, oi], in_basis[:, ii])

    coeff = torch.zeros((len(out_specs), len(in_specs)), dtype=torch.float64)
    for oi, ii, value in terms:
        coeff[oi, ii] += value
    rel_error = float(torch.linalg.vector_norm(residual_work) / initial_norm)
    out_device = torch.stack([
        _evaluate(spec, work.shape[0], device, weight.dtype) for spec in out_specs
    ], dim=1)
    in_device = torch.stack([
        _evaluate(spec, work.shape[1], device, weight.dtype) for spec in in_specs
    ], dim=1)
    # Keep the exact FP source residual when requested; otherwise the caller
    # explicitly opts into equation-only approximation.
    residual_tensor = residual_work.to(device=device, dtype=weight.dtype) if residual else None
    coeff_device = coeff.to(device=device, dtype=weight.dtype)
    layer = SymbolicRegressionLinear(out_device, in_device, coeff_device, residual_tensor, bias)
    equation_parameters = out_device.numel() + in_device.numel() + int(torch.count_nonzero(coeff_device))
    residual_parameters = residual_tensor.numel() if residual_tensor is not None else 0
    report = SymbolicReport(
        weight.numel(), equation_parameters, residual_parameters, len(terms),
        rel_error, time.perf_counter() - started, candidates
    )
    return layer, report
