"""Low-rank separable equation operators with compact exact residual storage.

For W[out, in], approximate W = U @ V + R_topk. The inference path
computes (x @ V.T) @ U.T and adds only retained residual entries. The omitted
residual is explicitly lossy and is reported through weight/output error.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct
import time

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class LowRankReport:
    shape: tuple[int, int]
    rank: int
    original_parameters: int
    factor_parameters: int
    retained_residual_values: int
    residual_fraction: float
    original_bytes: int
    factor_bytes: int
    residual_bitmap_bytes: int
    residual_value_bytes: int
    encoded_bytes: int
    storage_ratio: float
    relative_weight_error: float
    fit_seconds: float


class LowRankResidualLinear(nn.Module):
    _MAGIC = b"MORPHLR1"
    _DTYPE_TO_CODE = {torch.float16: 1, torch.float32: 2, torch.bfloat16: 3}
    _CODE_TO_DTYPE = {1: torch.float16, 2: torch.float32, 3: torch.bfloat16}

    """Direct low-rank projection plus an exact sparse residual correction."""

    def __init__(
        self,
        left: Tensor,
        right: Tensor,
        residual_indices: Tensor,
        residual_values: Tensor,
        shape: tuple[int, int],
    ) -> None:
        super().__init__()
        if left.ndim != 2 or right.ndim != 2:
            raise ValueError("left and right factors must be matrices")
        if left.shape[1] != right.shape[0] or tuple((left.shape[0], right.shape[1])) != tuple(shape):
            raise ValueError("factor shapes do not match requested matrix shape")
        if residual_indices.ndim != 1 or residual_values.ndim != 1:
            raise ValueError("residual indices and values must be vectors")
        if residual_indices.numel() != residual_values.numel():
            raise ValueError("residual index/value lengths differ")
        self.out_features, self.in_features = shape
        self.register_buffer("left", left.contiguous())
        self.register_buffer("right", right.contiguous())
        self.register_buffer("residual_indices", residual_indices.to(torch.int32).contiguous())
        self.register_buffer("residual_values", residual_values.to(torch.float32).contiguous())

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected {self.in_features} input features, got {x.shape[-1]}")
        original_shape = x.shape[:-1]
        flat = x.reshape(-1, self.in_features)
        dtype = torch.float32 if flat.dtype in (torch.float16, torch.bfloat16) else flat.dtype
        work = flat.to(dtype)
        left = self.left.to(dtype)
        right = self.right.to(dtype)
        out = (work @ right.T) @ left.T
        if self.residual_indices.numel():
            indices = self.residual_indices.to(torch.long)
            out_indices = torch.div(indices, self.in_features, rounding_mode="floor")
            in_indices = indices.remainder(self.in_features)
            contributions = work.index_select(1, in_indices) * self.residual_values.to(dtype)
            out.index_add_(1, out_indices, contributions)
        return out.to(flat.dtype).reshape(*original_shape, self.out_features)

    def to_bytes(self) -> bytes:
        """Serialize factors + packed residual bitmap + FP32 residual values."""
        dtype = self.left.dtype
        if dtype not in self._DTYPE_TO_CODE:
            raise TypeError(f"unsupported factor dtype: {dtype}")
        indices = self.residual_indices.to(torch.long)
        values = self.residual_values.to(torch.float32)
        if indices.numel():
            order = torch.argsort(indices)
            indices = indices.index_select(0, order)
            values = values.index_select(0, order)
        bitmap = torch.zeros(
            ((self.out_features * self.in_features + 7) // 8,),
            dtype=torch.uint8,
        )
        if indices.numel():
            byte_indices = torch.div(indices, 8, rounding_mode="floor")
            bit_values = torch.bitwise_left_shift(
                torch.ones_like(indices, dtype=torch.uint8),
                indices.remainder(8).to(torch.uint8),
            )
            bitmap.scatter_add_(0, byte_indices, bit_values)
        header = struct.pack(
            "<8sIIIII", self._MAGIC, self.out_features, self.in_features,
            self.left.shape[1], indices.numel(), self._DTYPE_TO_CODE[dtype],
        )
        left_bytes = bytes(self.left.detach().cpu().contiguous().untyped_storage())
        right_bytes = bytes(self.right.detach().cpu().contiguous().untyped_storage())
        bitmap_bytes = bytes(bitmap.untyped_storage()) if indices.numel() else b""
        values_bytes = bytes(values.detach().cpu().contiguous().untyped_storage())
        return header + left_bytes + right_bytes + bitmap_bytes + values_bytes

    @classmethod
    def from_bytes(cls, payload: bytes, *, device: torch.device | str = "cpu") -> "LowRankResidualLinear":
        """Load the versioned compact representation emitted by to_bytes()."""
        header_size = struct.calcsize("<8sIIIII")
        if len(payload) < header_size:
            raise ValueError("truncated MORPHLR1 header")
        magic, out_features, in_features, rank, residual_count, dtype_code = struct.unpack_from(
            "<8sIIIII", payload, 0
        )
        if magic != cls._MAGIC:
            raise ValueError("invalid MORPH low-rank magic/version")
        if dtype_code not in cls._CODE_TO_DTYPE:
            raise ValueError(f"unsupported MORPH factor dtype code: {dtype_code}")
        dtype = cls._CODE_TO_DTYPE[dtype_code]
        element_size = torch.empty((), dtype=dtype).element_size()
        left_size = out_features * rank * element_size
        right_size = rank * in_features * element_size
        bitmap_size = (out_features * in_features + 7) // 8 if residual_count else 0
        values_size = residual_count * 4
        expected_size = header_size + left_size + right_size + bitmap_size + values_size
        if len(payload) != expected_size:
            raise ValueError(f"MORPH payload size mismatch: expected {expected_size}, got {len(payload)}")
        offset = header_size
        left = torch.frombuffer(bytearray(payload[offset:offset + left_size]), dtype=dtype).clone()
        offset += left_size
        right = torch.frombuffer(bytearray(payload[offset:offset + right_size]), dtype=dtype).clone()
        offset += right_size
        bitmap = (
            torch.frombuffer(bytearray(payload[offset:offset + bitmap_size]), dtype=torch.uint8).clone()
            if bitmap_size else torch.empty((0,), dtype=torch.uint8)
        )
        offset += bitmap_size
        values = (
            torch.frombuffer(bytearray(payload[offset:offset + values_size]), dtype=torch.float32).clone()
            if residual_count else torch.empty((0,), dtype=torch.float32)
        )
        bit_positions = torch.arange(8, dtype=torch.uint8)
        selected = ((bitmap[:, None] >> bit_positions[None, :]) & 1).reshape(-1).to(torch.bool)
        indices = torch.nonzero(selected, as_tuple=False).reshape(-1)
        if indices.numel() != residual_count:
            raise ValueError("MORPH residual bitmap population does not match header")
        model = cls(
            left.reshape(out_features, rank), right.reshape(rank, in_features),
            indices, values, (out_features, in_features),
        )
        return model.to(device=device)

    def dense_weight(self) -> Tensor:
        """Validation-only reconstruction."""
        weight = self.left.to(torch.float32) @ self.right.to(torch.float32)
        if self.residual_indices.numel():
            weight = weight.clone()
            flat = weight.reshape(-1)
            flat[self.residual_indices.to(torch.long)] += self.residual_values.to(weight.dtype)
        return weight


def _randomized_svd(weight: Tensor, rank: int, oversample: int, power_iterations: int,
                    seed: int) -> tuple[Tensor, Tensor]:
    m, n = weight.shape
    qdim = min(min(m, n), rank + oversample)
    generator = torch.Generator(device=weight.device)
    generator.manual_seed(seed)
    omega = torch.randn((n, qdim), generator=generator, device=weight.device, dtype=torch.float32)
    source = weight.to(torch.float32)
    sample = source @ omega
    for _ in range(power_iterations):
        sample = source @ (source.T @ sample)
    q, _ = torch.linalg.qr(sample, mode="reduced")
    small = q.T @ source
    u_small, singular, vh = torch.linalg.svd(small, full_matrices=False)
    u = q @ u_small[:, :rank]
    root = singular[:rank].clamp_min(0).sqrt()
    left = u * root.unsqueeze(0)
    right = root.unsqueeze(1) * vh[:rank]
    return left.to(weight.dtype), right.to(weight.dtype)


def fit_low_rank_residual(
    weight: Tensor,
    *,
    rank: int,
    residual_fraction: float = 0.05,
    oversample: int = 16,
    power_iterations: int = 2,
    seed: int = 20261215,
) -> tuple[LowRankResidualLinear, LowRankReport]:
    """Fit a rank-r factorization and retain the largest residual entries exactly.

    The remaining (1-residual_fraction) residual entries are discarded. This is
    intentionally lossy; report.relative_weight_error measures the resulting
    total error. The residual bitmap is the compact on-disk index representation.
    """
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("weight must be a floating-point matrix")
    if rank < 1 or rank > min(weight.shape):
        raise ValueError("rank must be between 1 and min(weight.shape)")
    if not 0.0 <= residual_fraction <= 1.0:
        raise ValueError("residual_fraction must be in [0, 1]")
    started = time.perf_counter()
    source = weight.detach().contiguous()
    left, right = _randomized_svd(
        source, rank, oversample, power_iterations, seed
    )
    approximation = left.to(torch.float32) @ right.to(torch.float32)
    residual = source.to(torch.float32) - approximation
    count = math.floor(source.numel() * residual_fraction)
    if count:
        indices = torch.topk(residual.abs().reshape(-1), count, sorted=False).indices
        values = residual.reshape(-1).index_select(0, indices).to(torch.float32)
    else:
        indices = torch.empty((0,), device=source.device, dtype=torch.long)
        values = torch.empty((0,), device=source.device, dtype=source.dtype)
    model = LowRankResidualLinear(left, right, indices, values, tuple(source.shape)).to(source.device)
    reconstructed = model.dense_weight().to(torch.float32)
    error = float((reconstructed - source.to(torch.float32)).norm() /
                  source.to(torch.float32).norm().clamp_min(1e-30))
    original_bytes = source.numel() * source.element_size()
    factor_bytes = left.numel() * left.element_size() + right.numel() * right.element_size()
    bitmap_bytes = (source.numel() + 7) // 8 if count else 0
    residual_value_bytes = values.numel() * 4
    encoded_bytes = 28 + factor_bytes + bitmap_bytes + residual_value_bytes
    report = LowRankReport(
        shape=tuple(source.shape),
        rank=rank,
        original_parameters=source.numel(),
        factor_parameters=left.numel() + right.numel(),
        retained_residual_values=count,
        residual_fraction=count / source.numel(),
        original_bytes=original_bytes,
        factor_bytes=factor_bytes,
        residual_bitmap_bytes=bitmap_bytes,
        residual_value_bytes=residual_value_bytes,
        encoded_bytes=encoded_bytes,
        storage_ratio=original_bytes / max(encoded_bytes, 1),
        relative_weight_error=error,
        fit_seconds=time.perf_counter() - started,
    )
    return model, report
