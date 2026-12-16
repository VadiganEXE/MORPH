"""SVD + symbolic approximation + masked sparse correction.

The decoder reconstructs W_hat = U_k diag(s_k) Vh_k + f(i,j) + S,
where S contains exact-position additive corrections.  The sparse correction
mask is selected by a global Frobenius-error budget, not by assuming every
equation prediction is correct.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct
import zlib

import torch
from torch import Tensor

from .inventor import InventedEquation, _coordinate_grid, encode_equation, invent_equations


@dataclass(frozen=True)
class HybridReport:
    shape: tuple[int, int]
    rank: int
    equations: tuple[InventedEquation, ...]
    u: Tensor
    singular_values: Tensor
    vh: Tensor
    correction_indices: Tensor
    correction_values: Tensor
    reconstruction: Tensor
    relative_error: float
    equation_bytes: int
    svd_bytes: int
    sparse_bytes: int
    payload_bytes: int
    compressed_payload_bytes: int
    original_bytes: int
    original_compressed_bytes: int
    candidate_count: int
    equation_search_seconds: float

    def decode(self) -> Tensor:
        """Reconstruct from the stored SVD factors, equations, and sparse fixes."""
        low_rank = (
            self.u.to(torch.float64) * self.singular_values.to(torch.float64)
        ) @ self.vh.to(torch.float64)
        result = low_rank + _decode_equations(self.equations, self.shape)
        if self.correction_indices.numel():
            result.reshape(-1)[self.correction_indices] += self.correction_values.to(torch.float64)
        return result.to(dtype=self.reconstruction.dtype)

    @property
    def compression_ratio(self) -> float:
        return self.original_compressed_bytes / max(self.compressed_payload_bytes, 1)


def _tensor_bytes(tensor: Tensor) -> bytes:
    return bytes(tensor.detach().contiguous().cpu().untyped_storage())


def _decode_equations(equations: tuple[InventedEquation, ...], shape: tuple[int, int]) -> Tensor:
    if not equations:
        return torch.zeros(shape, dtype=torch.float64)
    xy = _coordinate_grid(shape, torch.float64)
    total = torch.zeros(xy.shape[0], dtype=torch.float64)
    for equation in equations:
        total += equation.evaluate(xy)
    return total.reshape(shape)


def _select_sparse_corrections(
    residual: Tensor, allowed_error: float, reference_energy: float | None = None
) -> tuple[Tensor, Tensor]:
    flat = residual.reshape(-1)
    energy = flat.square()
    total_energy = float(energy.sum())
    if total_energy == 0.0:
        return torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.float32)
    budget = (allowed_error ** 2) * (total_energy if reference_energy is None else reference_energy)
    order = torch.argsort(flat.abs(), descending=True)
    remaining = torch.cumsum(energy[order], dim=0)
    # Keep the smallest prefix whose omitted squared error is within budget.
    omitted = total_energy - remaining
    valid_counts = torch.nonzero(omitted <= budget, as_tuple=False)
    keep = int(valid_counts[0, 0]) + 1 if valid_counts.numel() else flat.numel()
    chosen = order[:keep]
    return chosen.to(torch.int64), flat[chosen].to(torch.float32)


def fit_svd_equation_sparse(
    weight: Tensor,
    *,
    rank: int,
    max_relative_error: float = 1e-3,
    max_equations: int = 4,
    population_size: int = 32,
    generations: int = 3,
    optimization_steps: int = 80,
    min_validation_r2: float = 0.02,
    seed: int = 1234,
) -> HybridReport:
    """Fit a truncated-SVD base, symbolic residual equations, and sparse fixes.

    max_relative_error bounds the final relative Frobenius reconstruction error
    up to floating-point serialization/rounding. Sparse values are additive
    deltas at exact flat indices; they override equation mistakes by correction.
    """
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("weight must be a floating-point 2-D tensor")
    if not (0 <= max_relative_error < 1):
        raise ValueError("max_relative_error must be in [0, 1)")
    rows, cols = weight.shape
    if not (1 <= rank <= min(rows, cols)):
        raise ValueError("rank must be between 1 and min(matrix dimensions)")

    source = weight.detach().to(device="cpu").contiguous()
    original = source.to(torch.float64)
    u64, s64, vh64 = torch.linalg.svd(original, full_matrices=False)
    # Store SVD factors in FP32 regardless of source dtype. This avoids
    # silently introducing FP16 factor-rounding error into the error budget.
    u = u64[:, :rank].to(torch.float32).contiguous()
    singular_values = s64[:rank].to(torch.float32).contiguous()
    vh = vh64[:rank, :].to(torch.float32).contiguous()
    low_rank = (u.to(torch.float64) * singular_values.to(torch.float64)) @ vh.to(torch.float64)
    post_svd = original - low_rank

    equation_report = invent_equations(
        post_svd.to(torch.float32),
        max_equations=max_equations,
        population_size=population_size,
        generations=generations,
        optimization_steps=optimization_steps,
        min_validation_r2=min_validation_r2,
        max_relative_error=max_relative_error,
        seed=seed,
    )
    equation_prediction = _decode_equations(equation_report.equations, (rows, cols))
    dense_residual = original - low_rank - equation_prediction

    # Select exact-position additive corrections. The remaining uncorrected
    # residual energy is explicitly bounded by the requested global error.
    indices, values = _select_sparse_corrections(
        dense_residual, max_relative_error, reference_energy=float(original.square().sum())
    )
    # Correction deltas use the source dtype so the serialized values and the
    # values used by the encoder-side reconstruction are identical.
    stored_values = values.to(dtype=source.dtype).contiguous()
    reconstructed = low_rank + equation_prediction
    if indices.numel():
        reconstructed.reshape(-1)[indices] += stored_values.to(torch.float64)
    reconstructed = reconstructed.to(dtype=source.dtype).to(torch.float64)
    relative_error = float(
        torch.linalg.vector_norm(reconstructed - original)
        / torch.linalg.vector_norm(original).clamp_min(1e-30)
    )

    equation_blob = b"".join(
        struct.pack("<I", len(encoded)) + encoded
        for encoded in (encode_equation(eq) for eq in equation_report.equations)
    )
    # Index + FP32 delta is the actual sparse payload, not a dense residual.
    if rows * cols <= 2**16:
        index_dtype = torch.uint16
    elif rows * cols < 2**32:
        index_dtype = torch.uint32
    else:
        index_dtype = torch.uint64
    encoded_indices = indices.to(index_dtype).contiguous()
    # Store correction deltas in the source tensor dtype. For FP16 weights
    # this halves value bytes; the final decode already rounds to source dtype.
    index_bytes = _tensor_bytes(encoded_indices)
    value_bytes = _tensor_bytes(stored_values)
    sparse_blob = index_bytes + value_bytes
    svd_blob = _tensor_bytes(u) + _tensor_bytes(singular_values) + _tensor_bytes(vh)
    payload = (
        struct.pack("<IIII", rows, cols, rank, len(equation_report.equations))
        + struct.pack("<I", len(equation_blob)) + equation_blob
        + struct.pack("<I", len(svd_blob)) + svd_blob
        + struct.pack("<I", len(sparse_blob)) + sparse_blob
    )
    original_blob = _tensor_bytes(source)
    return HybridReport(
        shape=(rows, cols),
        rank=rank,
        equations=equation_report.equations,
        u=u,
        singular_values=singular_values,
        vh=vh,
        correction_indices=indices,
        correction_values=stored_values,
        reconstruction=reconstructed.to(dtype=source.dtype),
        relative_error=relative_error,
        equation_bytes=len(equation_blob) + 4,
        svd_bytes=len(svd_blob),
        sparse_bytes=len(sparse_blob),
        payload_bytes=len(payload),
        compressed_payload_bytes=len(zlib.compress(payload, level=9)),
        original_bytes=len(original_blob),
        original_compressed_bytes=len(zlib.compress(original_blob, level=9)),
        candidate_count=equation_report.candidate_count,
        equation_search_seconds=equation_report.train_seconds,
    )
