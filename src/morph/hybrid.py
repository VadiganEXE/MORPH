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

from .inventor import InventedEquation, _coordinate_grid, decode_equation, encode_equation, invent_equations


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
    payload: bytes

    def to_bytes(self) -> bytes:
        """Return the actual compact binary representation."""
        return self.payload

    def decode(self) -> Tensor:
        """Decode the serialized payload, not the encoder-side working tensors."""
        return decode_hybrid(self.payload)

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


def decode_hybrid(payload: bytes) -> Tensor:
    """Decode a payload emitted by fit_svd_equation_sparse."""
    header_size = struct.calcsize("<IIIIIII")
    if len(payload) < header_size:
        raise ValueError("truncated hybrid payload")
    rows, cols, rank, equation_count, source_code, index_code, sparse_count = struct.unpack_from(
        "<IIIIIII", payload, 0
    )
    source_dtypes = {1: torch.float16, 2: torch.float32, 3: torch.float64, 4: torch.bfloat16}
    index_dtypes = {1: torch.uint16, 2: torch.uint32, 3: torch.uint64}
    if source_code not in source_dtypes or index_code not in index_dtypes:
        raise ValueError("unsupported hybrid payload dtype code")
    source_dtype = source_dtypes[source_code]
    index_dtype = index_dtypes[index_code]
    offset = header_size

    def read_section() -> bytes:
        nonlocal offset
        if offset + 4 > len(payload):
            raise ValueError("truncated hybrid section length")
        size = struct.unpack_from("<I", payload, offset)[0]
        offset += 4
        if offset + size > len(payload):
            raise ValueError("truncated hybrid section")
        section = payload[offset:offset + size]
        offset += size
        return section

    equation_blob = read_section()
    svd_blob = read_section()
    sparse_blob = read_section()
    if offset != len(payload):
        raise ValueError("unexpected trailing bytes in hybrid payload")

    equations = []
    equation_offset = 0
    for _ in range(equation_count):
        if equation_offset + 4 > len(equation_blob):
            raise ValueError("truncated equation record length")
        size = struct.unpack_from("<I", equation_blob, equation_offset)[0]
        equation_offset += 4
        if equation_offset + size > len(equation_blob):
            raise ValueError("truncated equation record")
        equations.append(decode_equation(equation_blob[equation_offset:equation_offset + size]))
        equation_offset += size
    if equation_offset != len(equation_blob):
        raise ValueError("unexpected trailing bytes in equation section")

    expected_svd_bytes = (rows * rank + rank + rank * cols) * 4
    if len(svd_blob) != expected_svd_bytes:
        raise ValueError("SVD section length does not match matrix shape and rank")
    factors = torch.frombuffer(bytearray(svd_blob), dtype=torch.float32).clone()
    cursor = 0
    u = factors[cursor:cursor + rows * rank].reshape(rows, rank)
    cursor += rows * rank
    singular_values = factors[cursor:cursor + rank]
    cursor += rank
    vh = factors[cursor:cursor + rank * cols].reshape(rank, cols)
    low_rank = (u.to(torch.float64) * singular_values.to(torch.float64)) @ vh.to(torch.float64)

    index_size = torch.empty((), dtype=index_dtype).element_size()
    value_size = torch.empty((), dtype=source_dtype).element_size()
    expected_sparse_bytes = sparse_count * (index_size + value_size)
    if len(sparse_blob) != expected_sparse_bytes:
        raise ValueError("sparse section length does not match correction count")
    index_bytes = sparse_count * index_size
    if sparse_count:
        indices = torch.frombuffer(bytearray(sparse_blob[:index_bytes]), dtype=index_dtype).to(torch.int64)
        values = torch.frombuffer(bytearray(sparse_blob[index_bytes:]), dtype=source_dtype).to(torch.float64)
    else:
        indices = torch.empty(0, dtype=torch.int64)
        values = torch.empty(0, dtype=torch.float64)

    result = low_rank + _decode_equations(tuple(equations), (rows, cols))
    if sparse_count:
        if int(indices.max()) >= rows * cols:
            raise ValueError("sparse correction index is outside the matrix")
        result.reshape(-1)[indices] += values
    return result.reshape(rows, cols).to(dtype=source_dtype)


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
    source_dtype_codes = {
        torch.float16: 1, torch.float32: 2, torch.float64: 3, torch.bfloat16: 4
    }
    index_dtype_codes = {torch.uint16: 1, torch.uint32: 2, torch.uint64: 3}
    if source.dtype not in source_dtype_codes:
        raise ValueError(f"unsupported source dtype for hybrid serialization: {source.dtype}")
    payload = (
        struct.pack(
            "<IIIIIII", rows, cols, rank, len(equation_report.equations),
            source_dtype_codes[source.dtype], index_dtype_codes[index_dtype],
            int(indices.numel()),
        )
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
        payload=payload,
    )
