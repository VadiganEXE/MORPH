"""Kronecker-sum factorization with direct factorized linear execution.

For W shaped (a*b, c*d), rearrange W into M shaped (a*c, b*d).
An SVD M ~= U diag(s) Vh yields W ~= sum_k s[k] kron(A[k], B[k]).
The forward path contracts the input with A and B directly and never
materializes the dense Kronecker products.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class DecompositionReport:
    original_parameters: int
    factor_parameters: int
    retained_terms: int
    relative_frobenius_error: float
    estimated_mac_ratio: float
    exact_reconstruction: bool


class KroneckerLinear(nn.Module):
    """Linear layer represented as a sum of Kronecker products.

    out_features = out_a * out_b
    in_features = in_a * in_b
    A factors have shape [rank, out_a, in_a].
    B factors have shape [rank, out_b, in_b].
    """

    def __init__(
        self,
        A: Tensor,
        B: Tensor,
        bias: Tensor | None = None,
    ) -> None:
        super().__init__()
        if A.ndim != 3 or B.ndim != 3 or A.shape[0] != B.shape[0]:
            raise ValueError("A and B must be rank-3 tensors with matching term counts")
        self.register_buffer("A", A.contiguous())
        self.register_buffer("B", B.contiguous())
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)

    @property
    def in_features(self) -> int:
        return self.A.shape[2] * self.B.shape[2]

    @property
    def out_features(self) -> int:
        return self.A.shape[1] * self.B.shape[1]

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected last dimension {self.in_features}, got {x.shape[-1]}")
        lead = x.shape[:-1]
        xa, xb = self.A.shape[2], self.B.shape[2]
        oa, ob = self.A.shape[1], self.B.shape[1]
        x4 = x.reshape(-1, xa, xb)
        # Sum over Kronecker terms: y[n,i,j] = sum_k,c,d x[n,c,d] A[k,i,c] B[k,j,d].
        y = torch.einsum("ncd,kac,kbd->nab", x4, self.A, self.B)
        y = y.reshape(*lead, oa * ob)
        if self.bias is not None:
            y = y + self.bias
        return y

    def dense_weight(self) -> Tensor:
        """Materialize the represented matrix for validation/export only."""
        return torch.einsum("kac,kbd->abcd", self.A, self.B).reshape(
            self.out_features, self.in_features
        )


def _rearrange_weight(weight: Tensor, out_factors: tuple[int, int], in_factors: tuple[int, int]) -> Tensor:
    oa, ob = out_factors
    ia, ib = in_factors
    if weight.shape != (oa * ob, ia * ib):
        raise ValueError("factor dimensions do not match weight shape")
    # W[o_a,o_b,i_a,i_b] -> M[o_a,i_a,o_b,i_b]
    return weight.reshape(oa, ob, ia, ib).permute(0, 2, 1, 3).reshape(oa * ia, ob * ib)


def decompose_kronecker(
    weight: Tensor,
    out_factors: Sequence[int],
    in_factors: Sequence[int],
    *,
    max_relative_error: float = 1e-3,
    max_terms: int | None = None,
    bias: Tensor | None = None,
) -> tuple[KroneckerLinear, DecompositionReport]:
    """Find the smallest Kronecker-sum rank meeting the Frobenius error bound.

    This routine performs a full SVD of the rearranged matrix. For very large
    tensors, use a truncated/randomized SVD implementation instead.
    """
    if weight.ndim != 2:
        raise ValueError("weight must be a 2-D matrix")
    if max_relative_error < 0:
        raise ValueError("max_relative_error must be non-negative")
    oa, ob = map(int, out_factors)
    ia, ib = map(int, in_factors)
    if min(oa, ob, ia, ib) <= 0:
        raise ValueError("all factor dimensions must be positive")

    original_dtype = weight.dtype
    work = weight.detach().to(dtype=torch.float64, device="cpu")
    rearranged = _rearrange_weight(work, (oa, ob), (ia, ib))
    u, s, vh = torch.linalg.svd(rearranged, full_matrices=False)
    energy = s.square()
    total = energy.sum().clamp_min(torch.finfo(energy.dtype).tiny)
    tail = torch.cat((energy.flip(0).cumsum(0).flip(0), energy.new_zeros(1)))
    limit = min(len(s), max_terms if max_terms is not None else len(s))
    chosen = limit
    for rank in range(1, limit + 1):
        rel = float(torch.sqrt(tail[rank] / total))
        if rel <= max_relative_error:
            chosen = rank
            break

    root = torch.sqrt(s[:chosen])
    A = (u[:, :chosen] * root).T.reshape(chosen, oa, ia)
    B = (vh[:chosen, :] * root[:, None]).reshape(chosen, ob, ib)
    A = A.to(device=weight.device, dtype=original_dtype)
    B = B.to(device=weight.device, dtype=original_dtype)
    layer = KroneckerLinear(A, B, bias=bias)

    reconstructed = layer.dense_weight().to(dtype=torch.float64, device="cpu")
    error = float(torch.linalg.vector_norm(work - reconstructed) / torch.linalg.vector_norm(work).clamp_min(1e-30))
    factor_params = A.numel() + B.numel() + (bias.numel() if bias is not None else 0)
    original_params = weight.numel() + (bias.numel() if bias is not None else 0)
    # One input vector: each term applies two small matrix contractions.
    base_macs = weight.shape[0] * weight.shape[1]
    factored_macs = chosen * (oa * ia * ob + oa * ob * ib)
    report = DecompositionReport(
        original_parameters=original_params,
        factor_parameters=factor_params,
        retained_terms=chosen,
        relative_frobenius_error=error,
        estimated_mac_ratio=float(base_macs / max(factored_macs, 1)),
        exact_reconstruction=error <= 1e-10,
    )
    return layer, report
