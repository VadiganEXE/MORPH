"""Tolerance-window equation decoding with packed override masks.

Representation:
    base = truncated-SVD(W) + symbolic_equation(post-SVD residual)
    W_hat = base * (~override_mask) + override_values

An override stores the ORIGINAL weight, not an additive delta. This guarantees
that a bad equation prediction is completely suppressed at that coordinate.
The tolerance is selected against a whole-matrix relative Frobenius budget.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct
import time
import zlib

import torch
from torch import Tensor

from .inventor import InventedEquation, _coordinate_grid, decode_equation, encode_equation, invent_equations


_MAGIC = b"MRP2"
_DTYPES = {torch.float16: 1, torch.float32: 2, torch.float64: 3, torch.bfloat16: 4}
_CODES = {value: key for key, value in _DTYPES.items()}


@dataclass(frozen=True)
class MaskedReport:
    shape: tuple[int, int]
    rank: int
    equations: tuple[InventedEquation, ...]
    epsilon: float
    hit_rate: float
    override_count: int
    override_mask: Tensor
    override_values: Tensor
    reconstruction: Tensor
    relative_error: float
    equation_bytes: int
    svd_bytes: int
    mask_bytes: int
    override_value_bytes: int
    payload_bytes: int
    compressed_payload_bytes: int
    original_bytes: int
    original_compressed_bytes: int
    candidate_count: int
    search_seconds: float
    payload: bytes

    @property
    def compression_ratio(self) -> float:
        return self.original_compressed_bytes / max(self.compressed_payload_bytes, 1)

    def to_bytes(self) -> bytes:
        return self.payload

    def decode(self) -> Tensor:
        return decode_masked(self.payload)


def _raw(t: Tensor) -> bytes:
    return bytes(t.detach().contiguous().cpu().untyped_storage())


def _equation_sum(equations: tuple[InventedEquation, ...], shape: tuple[int, int]) -> Tensor:
    if not equations:
        return torch.zeros(shape, dtype=torch.float64)
    xy = _coordinate_grid(shape, torch.float64)
    result = torch.zeros(xy.shape[0], dtype=torch.float64)
    for equation in equations:
        result += equation.evaluate(xy)
    return result.reshape(shape)


def _choose_epsilon(error: Tensor, reference: Tensor, budget: float) -> float:
    """Largest threshold whose uncorrected entries stay within the L2 budget."""
    absolute = error.abs().reshape(-1)
    total_allowed = (budget * torch.linalg.vector_norm(reference)).square()
    order = torch.sort(absolute, descending=True).values
    squared = order.square()
    # For threshold eps, entries <= eps remain uncorrected.
    suffix = torch.cumsum(squared.flip(0), 0).flip(0)
    # Candidate thresholds are sorted unique absolute errors. Binary search
    # for the largest epsilon whose omitted squared error <= allowed.
    lo, hi = 0, order.numel()
    while lo < hi:
        mid = (lo + hi) // 2
        eps = order[mid]
        remaining = error.abs().masked_fill(error.abs() > eps, 0.0).square().sum()
        if remaining <= total_allowed:
            hi = mid
        else:
            lo = mid + 1
    if lo >= order.numel():
        return float(order[-1]) if order.numel() else 0.0
    # Move threshold just below the first value that must be overridden.
    return float(order[lo])


def _pack_mask(mask: Tensor) -> bytes:
    bits = mask.reshape(-1).to(torch.uint8).cpu()
    packed = torch.zeros((bits.numel() + 7) // 8, dtype=torch.uint8)
    for bit in range(8):
        positions = torch.arange(bit, bits.numel(), 8)
        if positions.numel():
            packed[:positions.numel()] |= bits[positions] << bit
    return _raw(packed)


def _unpack_mask(data: bytes, count: int) -> Tensor:
    packed = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(torch.int64)
    shifts = torch.arange(8, dtype=torch.int64)
    bits = ((packed[:, None] >> shifts[None, :]) & 1).reshape(-1)[:count]
    return bits.bool()


def decode_masked(payload: bytes) -> Tensor:
    """Decode packed mask + absolute-value overrides; validates section sizes."""
    header = struct.Struct("<4sIIIIII")
    if len(payload) < header.size:
        raise ValueError("truncated masked payload")
    magic, rows, cols, rank, equation_count, dtype_code, override_count = header.unpack_from(payload)
    if magic != _MAGIC or dtype_code not in _CODES:
        raise ValueError("unsupported masked payload header")
    dtype = _CODES[dtype_code]
    offset = header.size

    def section() -> bytes:
        nonlocal offset
        if offset + 4 > len(payload):
            raise ValueError("truncated section header")
        size = struct.unpack_from("<I", payload, offset)[0]
        offset += 4
        if offset + size > len(payload):
            raise ValueError("truncated section")
        result = payload[offset:offset + size]
        offset += size
        return result

    eq_blob, svd_blob, mask_blob, values_blob = section(), section(), section(), section()
    if offset != len(payload):
        raise ValueError("unexpected trailing bytes")
    equations, pos = [], 0
    for _ in range(equation_count):
        if pos + 4 > len(eq_blob):
            raise ValueError("truncated equation length")
        size = struct.unpack_from("<I", eq_blob, pos)[0]
        pos += 4
        if pos + size > len(eq_blob):
            raise ValueError("truncated equation data")
        equations.append(decode_equation(eq_blob[pos:pos + size]))
        pos += size
    if pos != len(eq_blob):
        raise ValueError("unexpected equation bytes")
    # SVD factors are stored as FP16. The encoder reconstructs from these
    # exact stored factors before calculating overrides, so factor rounding
    # is included in the global error budget rather than hidden.
    expected = (rows * rank + rank + rank * cols) * 2
    if len(svd_blob) != expected:
        raise ValueError("invalid SVD section size")
    factors = (torch.frombuffer(bytearray(svd_blob), dtype=torch.float16).clone()
               if svd_blob else torch.empty(0, dtype=torch.float16))
    p = 0
    u = factors[p:p + rows * rank].reshape(rows, rank); p += rows * rank
    s = factors[p:p + rank]; p += rank
    vh = factors[p:p + rank * cols].reshape(rank, cols)
    base = (u.double() * s.double()) @ vh.double()
    base += _equation_sum(tuple(equations), (rows, cols))
    expected_mask = (rows * cols + 7) // 8
    if len(mask_blob) != expected_mask or len(values_blob) != override_count * torch.empty((), dtype=dtype).element_size():
        raise ValueError("invalid mask or override-value section size")
    mask = _unpack_mask(mask_blob, rows * cols)
    if int(mask.sum()) != override_count:
        raise ValueError("override mask population does not match header")
    if override_count:
        values = torch.frombuffer(bytearray(values_blob), dtype=dtype).clone().double()
        base.reshape(-1)[mask] = values
    return base.reshape(rows, cols).to(dtype)


def fit_masked_svd_equation(
    weight: Tensor,
    *,
    rank: int,
    max_relative_error: float = 0.01,
    max_equations: int = 4,
    population_size: int = 32,
    generations: int = 3,
    optimization_steps: int = 80,
    min_validation_r2: float = 0.02,
    seed: int = 1234,
) -> MaskedReport:
    """Fit SVD + symbolic residual equation + tolerance-window overrides."""
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("weight must be a floating-point 2-D matrix")
    if not 0 <= max_relative_error < 1:
        raise ValueError("max_relative_error must be in [0, 1)")
    if max_equations < 0:
        raise ValueError("max_equations must be non-negative")
    rows, cols = weight.shape
    if not 0 <= rank <= min(rows, cols):
        raise ValueError("rank outside matrix dimensions")
    started = time.perf_counter()
    source = weight.detach().cpu().contiguous()
    original = source.double()
    if rank:
        u0, s0, vh0 = torch.linalg.svd(original, full_matrices=False)
        u = u0[:, :rank].half().contiguous()
        s = s0[:rank].half().contiguous()
        vh = vh0[:rank].half().contiguous()
        # Build from the quantized-on-disk FP16 factors. Any precision loss is
        # corrected by the same explicit override/error-budget mechanism.
        low_rank = (u.double() * s.double()) @ vh.double()
    else:
        # Rank zero is the essential control: search equations on the original
        # matrix without SVD preprocessing.
        u = torch.empty((rows, 0), dtype=torch.float16)
        s = torch.empty((0,), dtype=torch.float16)
        vh = torch.empty((0, cols), dtype=torch.float16)
        low_rank = torch.zeros_like(original)
    post_svd = original - low_rank
    if max_equations:
        found = invent_equations(
            post_svd.float(), max_equations=max_equations,
            population_size=population_size, generations=generations,
            optimization_steps=optimization_steps,
            min_validation_r2=min_validation_r2, max_relative_error=max_relative_error, seed=seed,
        )
        eq = tuple(found.equations)
        candidate_count = found.candidate_count
    else:
        eq = ()
        candidate_count = 0
    dtype_code = _DTYPES.get(source.dtype)
    if dtype_code is None:
        raise ValueError(f"unsupported dtype: {source.dtype}")
    svd_blob = _raw(u) + _raw(s) + _raw(vh)
    original_blob = _raw(source)
    original_compressed_bytes = len(zlib.compress(original_blob, 9))

    # A fitted equation is not automatically a useful compression term.
    # Evaluate every prefix (including zero equations) using the exact final
    # wire format, then retain only the smallest valid serialized payload.
    best = None
    for count in range(len(eq) + 1):
        selected = eq[:count]
        base = low_rank + _equation_sum(selected, (rows, cols))
        error = original - base
        epsilon = _choose_epsilon(error, original, max_relative_error)
        mask = error.abs() > epsilon
        remaining_error = error.masked_fill(mask, 0.0)
        relative_error = float(
            torch.linalg.vector_norm(remaining_error)
            / torch.linalg.vector_norm(original).clamp_min(1e-30)
        )
        while relative_error > max_relative_error and epsilon > 0:
            epsilon = math.nextafter(epsilon, 0.0)
            mask = error.abs() > epsilon
            remaining_error = error.masked_fill(mask, 0.0)
            relative_error = float(
                torch.linalg.vector_norm(remaining_error)
                / torch.linalg.vector_norm(original).clamp_min(1e-30)
            )

        # Overrides contain absolute source values. The decoder discards the
        # equation prediction at those positions; no accumulated delta error.
        values = source.double().reshape(-1)[mask.reshape(-1)].to(source.dtype).contiguous()
        reconstructed = base.clone()
        reconstructed.masked_fill_(mask, 0.0)
        reconstructed.reshape(-1)[mask.reshape(-1)] = values.double()
        reconstructed = reconstructed.to(source.dtype)
        final_error = float(
            torch.linalg.vector_norm(reconstructed.double() - original)
            / torch.linalg.vector_norm(original).clamp_min(1e-30)
        )
        if final_error > max_relative_error + 1e-7:
            continue

        mask_blob = _pack_mask(mask)
        value_blob = _raw(values)
        eq_blob = b"".join(
            struct.pack("<I", len(blob)) + blob
            for blob in (encode_equation(equation) for equation in selected)
        )
        sections = (eq_blob, svd_blob, mask_blob, value_blob)
        payload = struct.pack(
            "<4sIIIIII", _MAGIC, rows, cols, rank, len(selected),
            dtype_code, int(mask.sum())
        )
        payload += b"".join(struct.pack("<I", len(part)) + part for part in sections)
        compressed_bytes = len(zlib.compress(payload, 9))
        score = (compressed_bytes, len(payload))
        if best is None or score < best[0]:
            best = (
                score, selected, epsilon, mask, values, reconstructed,
                final_error, len(eq_blob) + 4, len(mask_blob),
                len(value_blob), payload, compressed_bytes,
            )

    if best is None:
        raise RuntimeError("no equation prefix satisfied the reconstruction error budget")
    (
        _, eq, epsilon, mask, values, reconstructed, final_error,
        equation_bytes, mask_bytes, override_value_bytes, payload,
        compressed_payload_bytes,
    ) = best
    return MaskedReport(
        shape=(rows, cols), rank=rank, equations=eq, epsilon=epsilon,
        hit_rate=1.0 - int(mask.sum()) / mask.numel(), override_count=int(mask.sum()),
        override_mask=mask, override_values=values, reconstruction=reconstructed,
        relative_error=final_error, equation_bytes=equation_bytes,
        svd_bytes=len(svd_blob), mask_bytes=mask_bytes, override_value_bytes=override_value_bytes,
        payload_bytes=len(payload), compressed_payload_bytes=compressed_payload_bytes,
        original_bytes=len(original_blob), original_compressed_bytes=original_compressed_bytes,
        candidate_count=candidate_count, search_seconds=time.perf_counter() - started, payload=payload,
    )
