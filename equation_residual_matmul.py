"""Equation-generated matrix multiplication with sparse exact residuals.

For W[out, in], represent each output row by a compact equation program:
    W_hat[r,c] = equation(program[r], r, c) + sparse_delta[r,c]

Inference never expands the full matrix. It generates equation weights in row
blocks, multiplies each block by x, then applies CSR residual corrections:
    y[r] += sum_j delta[r,j] * x[col_idx[r,j]]

All nonzero deltas give exact reconstruction (subject to storage dtype).
Dropping small deltas is an explicitly lossy mode controlled by encode().
Requires PyTorch; no optional compression package is needed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor

# Equation opcodes. The equation bank is shared by every output row.
CONSTANT = 0
AFFINE = 1          # a + b*r + c*col
QUADRATIC = 2       # a + b*r + c*col + d*r² + e*r*col + f*col²
SINE = 3            # a*sin(b*(r*I+col)+c) + d
MODULAR_RAMP = 4    # remainder(a*(r*I+col)+b, period) + offset


def evaluate_equations(
    row: Tensor, col: Tensor, in_features: int, opcodes: Tensor, params: Tensor
) -> Tensor:
    """Evaluate one equation program per row over a broadcast row/column grid."""
    idx = row.to(torch.float32) * in_features + col.to(torch.float32)
    r = row.to(torch.float32)
    c = col.to(torch.float32)
    op = opcodes
    p = params
    # opcodes/params are indexed per row; callers pass matching broadcast shapes.
    out = torch.empty(torch.broadcast_shapes(r.shape, c.shape), device=r.device, dtype=torch.float32)
    m = op == CONSTANT
    if m.any():
        out[m] = p[m, 0]
    m = op == AFFINE
    if m.any():
        out[m] = p[m, 0] + p[m, 1] * r[m] + p[m, 2] * c[m]
    m = op == QUADRATIC
    if m.any():
        out[m] = (
            p[m, 0] + p[m, 1] * r[m] + p[m, 2] * c[m]
            + p[m, 3] * r[m].square() + p[m, 4] * r[m] * c[m]
            + p[m, 5] * c[m].square()
        )
    m = op == SINE
    if m.any():
        out[m] = p[m, 0] * torch.sin(p[m, 1] * idx[m] + p[m, 2]) + p[m, 3]
    m = op == MODULAR_RAMP
    if m.any():
        out[m] = torch.remainder(p[m, 0] * idx[m] + p[m, 1], p[m, 2]) + p[m, 3]
    invalid = ~(
        (op == CONSTANT) | (op == AFFINE) | (op == QUADRATIC)
        | (op == SINE) | (op == MODULAR_RAMP)
    )
    if invalid.any():
        raise ValueError(f"unsupported equation opcode(s): {op[invalid].unique().tolist()}")
    return out


@dataclass
class EquationResidualLinear:
    """Compact equation bank plus CSR sparse residual correction."""

    in_features: int
    out_features: int
    opcodes: Tensor          # [K], int64
    params: Tensor           # [K, 6], float32
    row_program: Tensor      # [out_features], int64
    row_ptr: Tensor          # [out_features + 1], int64
    col_idx: Tensor          # [nnz], int32/int64
    delta: Tensor            # [nnz], floating point

    def __post_init__(self) -> None:
        if self.in_features <= 0 or self.out_features <= 0:
            raise ValueError("matrix dimensions must be positive")
        if self.opcodes.ndim != 1 or self.params.shape != (self.opcodes.numel(), 6):
            raise ValueError("opcodes must be [K] and params must be [K,6]")
        if self.row_program.shape != (self.out_features,):
            raise ValueError("row_program must have one program ID per output row")
        if self.row_ptr.shape != (self.out_features + 1,):
            raise ValueError("row_ptr must have out_features + 1 entries")
        if self.col_idx.ndim != 1 or self.delta.ndim != 1 or self.col_idx.numel() != self.delta.numel():
            raise ValueError("col_idx and delta must be equal-length vectors")
        if int(self.row_ptr[0]) != 0 or int(self.row_ptr[-1]) != self.delta.numel():
            raise ValueError("invalid CSR row_ptr bounds")
        if bool((self.row_ptr[1:] < self.row_ptr[:-1]).any()):
            raise ValueError("row_ptr must be monotonically nondecreasing")
        if self.col_idx.numel() and (
            int(self.col_idx.min()) < 0 or int(self.col_idx.max()) >= self.in_features
        ):
            raise ValueError("residual column index out of range")
        if self.row_program.numel() and (
            int(self.row_program.min()) < 0 or int(self.row_program.max()) >= self.opcodes.numel()
        ):
            raise ValueError("row program index out of range")

    @property
    def residual_count(self) -> int:
        return self.delta.numel()

    @property
    def residual_fraction(self) -> float:
        return self.residual_count / (self.in_features * self.out_features)

    def to(self, device: torch.device | str) -> "EquationResidualLinear":
        return EquationResidualLinear(
            self.in_features, self.out_features,
            self.opcodes.to(device), self.params.to(device), self.row_program.to(device),
            self.row_ptr.to(device), self.col_idx.to(device), self.delta.to(device),
        )

    @classmethod
    def encode(
        cls,
        weight: Tensor,
        opcodes: Tensor,
        params: Tensor,
        *,
        drop_below: float = 0.0,
        residual_dtype: torch.dtype | None = None,
    ) -> "EquationResidualLinear":
        """Fit the best supplied equation independently per row, then CSR-encode deltas.

        Each candidate equation is scored by squared row error. Residuals with
        abs(delta) <= drop_below are omitted; use 0 for exact correction.
        The equation bank is intentionally supplied by the caller so candidate
        generation/search remains separate from the inference representation.
        """
        if weight.ndim != 2 or not weight.is_floating_point():
            raise TypeError("weight must be a 2-D floating-point tensor")
        if opcodes.ndim != 1 or params.shape != (opcodes.numel(), 6) or not opcodes.numel():
            raise ValueError("invalid equation bank")
        if drop_below < 0:
            raise ValueError("drop_below must be nonnegative")
        w = weight.detach().to(torch.float32)
        out_features, in_features = w.shape
        rows = torch.arange(out_features, device=w.device, dtype=torch.long)[:, None]
        cols = torch.arange(in_features, device=w.device, dtype=torch.long)[None, :]
        # Evaluate each candidate row-wise. Temporary storage is one candidate
        # matrix at a time; the serialized representation never stores W.
        best_error = torch.full((out_features,), float("inf"), device=w.device)
        best_program = torch.zeros(out_features, dtype=torch.long, device=w.device)
        for k in range(opcodes.numel()):
            op_grid = opcodes[k].expand(out_features, in_features)
            p_grid = params[k].expand(out_features, in_features, 6)
            candidate = evaluate_equations(
                rows.expand(out_features, in_features),
                cols.expand(out_features, in_features),
                in_features,
                op_grid,
                p_grid,
            )
            error = (w - candidate).square().sum(dim=1)
            take = error < best_error
            best_error[take] = error[take]
            best_program[take] = k

        # Recompute the selected equation in row blocks so no second full
        # candidate bank or full reconstructed matrix is retained.
        base = torch.empty_like(w)
        for r in range(out_features):
            k = int(best_program[r])
            rr = torch.full((in_features,), r, device=w.device, dtype=torch.long)
            cc = torch.arange(in_features, device=w.device, dtype=torch.long)
            base[r] = evaluate_equations(
                rr, cc, in_features,
                opcodes[k].expand(in_features),
                params[k].expand(in_features, 6),
            )
        residual = w - base
        mask = residual.abs() > drop_below
        row_counts = mask.sum(dim=1, dtype=torch.long)
        row_ptr = torch.cat((torch.zeros(1, device=w.device, dtype=torch.long), row_counts.cumsum(0)))
        coords = mask.nonzero(as_tuple=False)
        values = residual[mask]
        if residual_dtype is not None:
            values = values.to(residual_dtype)
        return cls(
            in_features, out_features, opcodes.to(w.device, torch.long),
            params.to(w.device, torch.float32), best_program, row_ptr,
            coords[:, 1].to(torch.int32), values,
        )

    def __call__(self, x: Tensor, *, row_block: int = 32) -> Tensor:
        """Compute x @ W.T without expanding the complete W.

        Equation-generated weights exist only for the current row block.
        Sparse residuals are applied afterward as exact delta*x corrections.
        Supports arbitrary leading batch dimensions.
        """
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected last input dimension {self.in_features}, got {x.shape[-1]}")
        if row_block <= 0:
            raise ValueError("row_block must be positive")
        device = x.device
        dtype = x.dtype
        flat = x.reshape(-1, self.in_features)
        opcodes = self.opcodes.to(device)
        params = self.params.to(device)
        row_program = self.row_program.to(device)
        result = torch.empty((flat.shape[0], self.out_features), device=device, dtype=torch.float32)
        cols = torch.arange(self.in_features, device=device, dtype=torch.long)
        for start in range(0, self.out_features, row_block):
            end = min(start + row_block, self.out_features)
            rows = torch.arange(start, end, device=device, dtype=torch.long)
            row_grid = rows[:, None].expand(-1, self.in_features)
            col_grid = cols[None, :].expand(end - start, -1)
            program_grid = row_program[start:end, None].expand(-1, self.in_features)
            equation = evaluate_equations(
                row_grid, col_grid, self.in_features,
                opcodes[program_grid], params[program_grid],
            )
            result[:, start:end] = flat.float() @ equation.to(torch.float32).T

        # CSR residual correction: each row touches only its stored coordinates.
        row_ptr = self.row_ptr.to(device)
        col_idx = self.col_idx.to(device, torch.long)
        delta = self.delta.to(device, torch.float32)
        for r in range(self.out_features):
            lo, hi = int(row_ptr[r]), int(row_ptr[r + 1])
            if lo != hi:
                result[:, r] += (flat[:, col_idx[lo:hi]].float() * delta[lo:hi]).sum(dim=-1)
        return result.reshape(*x.shape[:-1], self.out_features).to(dtype)

    def dense(self, *, device: torch.device | str | None = None, dtype: torch.dtype = torch.float32) -> Tensor:
        """Materialize only when explicitly requested for validation/export."""
        dev = torch.device(device) if device is not None else self.params.device
        rows = torch.arange(self.out_features, device=dev, dtype=torch.long)[:, None]
        cols = torch.arange(self.in_features, device=dev, dtype=torch.long)[None, :]
        program = self.row_program.to(dev)[:, None].expand(-1, self.in_features)
        base = evaluate_equations(
            rows.expand(-1, self.in_features), cols.expand(self.out_features, -1),
            self.in_features, self.opcodes.to(dev)[program], self.params.to(dev)[program],
        )
        out = base
        ptr, ci, dv = self.row_ptr.to(dev), self.col_idx.to(dev, torch.long), self.delta.to(dev, torch.float32)
        for r in range(self.out_features):
            lo, hi = int(ptr[r]), int(ptr[r + 1])
            if lo != hi:
                out[r, ci[lo:hi]] += dv[lo:hi]
        return out.to(dtype)


def default_equation_bank(device: torch.device | str = "cpu") -> tuple[Tensor, Tensor]:
    """Compact starter bank: zero, affine, quadratic, sine, modular ramp."""
    opcodes = torch.tensor([CONSTANT, AFFINE, QUADRATIC, SINE, MODULAR_RAMP], device=device)
    params = torch.zeros((5, 6), device=device, dtype=torch.float32)
    # zero
    # affine / quadratic coefficients are caller-fitted or supplied.
    # sine: amplitude=0.12, frequency=0.017, phase=0, offset=0
    params[3, :4] = torch.tensor([0.12, 0.017, 0.0, 0.0], device=device)
    # modular ramp: scale=0.002, phase=0, period=0.06, offset=-0.03
    params[4, :4] = torch.tensor([0.002, 0.0, 0.06, -0.03], device=device)
    return opcodes, params
