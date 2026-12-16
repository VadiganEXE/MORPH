"""Tile-local mixed equation search with quantized residuals on real Kimi weights.

For each 64x64 tile, evaluate independent candidates: low-rank SVD, additive
row/column equations, polynomial coordinate surfaces, scalar value clusters,
and sequential combinations. For each base, quantize the residual at 2/3/4/8
bits (or omit it), then select the smallest representation meeting both
relative Frobenius and activation-output error <= 5%.

The benchmark uses real MXFP4-decoded Kimi expert weights. It reports bytes
including equation parameters, packed residual codes, and FP16 residual scales.
"""
from __future__ import annotations

import json
import math
import os
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F

from huggingface_hub import hf_hub_download
from safetensors import safe_open

from kimi_real_weights import BUNDLE, LAYERS_AND_PROJECTIONS, REPO, decode_mxfp4


TILE = int(os.environ.get("MORPH_TILE_SIZE", "64"))
GRID = int(os.environ.get("MORPH_TILE_GRID", "4"))
RESULT_SUFFIX = os.environ.get("MORPH_RESULT_SUFFIX", "")
ERROR_LIMIT = 0.05
RESIDUAL_BITS = (0, 1, 2, 3, 4, 8)
SCALE_FORMATS = ("fp16", "e8m0")
SVD_RANKS = (2, 4, 8, 12, 16)
CLUSTERS = (8, 16, 32)
BATCH = 128
SEED = 20261215


def packed_bytes(count: int, bits: int) -> int:
    return (count * bits + 7) // 8


def pack_signed_codes(q: torch.Tensor, bits: int, qmax: int) -> bytes:
    codes = (q.reshape(-1).to(torch.int64) + qmax)
    positions = torch.arange(codes.numel(), dtype=torch.int64) * bits
    byte_indices = torch.div(positions, 8, rounding_mode="floor")
    offsets = positions.remainder(8)
    packed = torch.zeros(packed_bytes(codes.numel(), bits), dtype=torch.int64)
    packed.scatter_add_(0, byte_indices, (codes << offsets) & 255)
    crossing = offsets + bits > 8
    if bool(crossing.any()):
        packed.scatter_add_(
            0,
            byte_indices[crossing] + 1,
            codes[crossing] >> (8 - offsets[crossing]),
        )
    return bytes(packed.to(torch.uint8).tolist())


def unpack_signed_codes(payload: bytes, count: int, bits: int, qmax: int) -> torch.Tensor:
    packed = torch.tensor(list(payload), dtype=torch.int64)
    positions = torch.arange(count, dtype=torch.int64) * bits
    byte_indices = torch.div(positions, 8, rounding_mode="floor")
    offsets = positions.remainder(8)
    codes = (packed[byte_indices] >> offsets) & ((1 << bits) - 1)
    crossing = offsets + bits > 8
    if bool(crossing.any()):
        high = packed[byte_indices[crossing] + 1] << (8 - offsets[crossing])
        codes[crossing] |= high & ((1 << bits) - 1)
    return codes - qmax


def validate_bitpacking() -> None:
    generator = torch.Generator().manual_seed(SEED)
    for bits in (1, 2, 3, 4, 8):
        qmax = (1 << (bits - 1)) - 1 if bits > 1 else 0
        if bits == 1:
            values = torch.randint(0, 2, (257,), generator=generator, dtype=torch.int64)
        else:
            values = torch.randint(-qmax, qmax + 1, (257,), generator=generator, dtype=torch.int64)
        packed = pack_signed_codes(values, bits, qmax)
        decoded = unpack_signed_codes(packed, values.numel(), bits, qmax)
        if not torch.equal(values, decoded):
            raise AssertionError(f"{bits}-bit residual packing failed round-trip")


def quantize_residual(
    residual: torch.Tensor, bits: int, scale_format: str
) -> tuple[torch.Tensor, int, dict]:
    if bits == 0:
        return torch.zeros_like(residual), 0, {
            "scale_groups": 0, "code_bytes": 0, "scale_bytes": 0,
            "scale_format": "none", "entropy_coded": False,
        }
    if bits == 1:
        flat = residual.float().reshape(-1)
        groups = flat.reshape(-1, 32)
        means = groups.abs().mean(dim=1)
        active = means > 0
        base_exponent = torch.round(torch.log2(means.clamp_min(1e-30)))
        base_exponent = torch.where(active, base_exponent, torch.full_like(base_exponent, -126))
        exponent_candidates = (
            base_exponent[:, None]
            + torch.tensor([-2.0, -1.0, 0.0, 1.0])[None, :]
        ).clamp(-126, 127)
        scale_candidates = torch.pow(2.0, exponent_candidates)
        signs = torch.where(groups >= 0, 1.0, -1.0)
        recon_candidates = signs[:, None, :] * scale_candidates[:, :, None]
        candidate_errors = (recon_candidates - groups[:, None, :]).square().sum(dim=2)
        best_indices = candidate_errors.argmin(dim=1)
        row_indices = torch.arange(groups.shape[0])
        exponent = exponent_candidates[row_indices, best_indices]
        scales = torch.pow(2.0, exponent)
        reconstructed = (signs * scales[:, None]).reshape_as(residual)
        binary_codes = (groups >= 0).to(torch.int64).reshape(-1)
        bit_positions = torch.arange(binary_codes.numel(), dtype=torch.int64)
        byte_indices = torch.div(bit_positions, 8, rounding_mode="floor")
        offsets = bit_positions.remainder(8)
        packed = torch.zeros(packed_bytes(binary_codes.numel(), 1), dtype=torch.int64)
        packed.scatter_add_(0, byte_indices, binary_codes << offsets)
        raw_codes = bytes(packed.to(torch.uint8).tolist())
        compressed_codes = zlib.compress(raw_codes, level=9)
        entropy_coded = len(compressed_codes) < len(raw_codes)
        code_bytes = len(compressed_codes) if entropy_coded else len(raw_codes)
        exponent_codes = (exponent.to(torch.int16) + 127).to(torch.uint8)
        raw_scale_payload = bytes(exponent_codes.tolist())
        compressed_scales = zlib.compress(raw_scale_payload, level=9)
        scale_entropy_coded = len(compressed_scales) < len(raw_scale_payload)
        scale_bytes = len(compressed_scales) if scale_entropy_coded else len(raw_scale_payload)
        return reconstructed, code_bytes + scale_bytes, {
            "scale_groups": exponent.numel(),
            "code_bytes": code_bytes,
            "raw_code_bytes": len(raw_codes),
            "scale_bytes": scale_bytes,
            "raw_scale_bytes": len(raw_scale_payload),
            "scale_format": "e8m0",
            "entropy_coded": entropy_coded,
            "scale_entropy_coded": scale_entropy_coded,
        }
    qmax = (1 << (bits - 1)) - 1
    flat = residual.float().reshape(-1)
    groups = flat.reshape(-1, 32)
    required_scales = groups.abs().amax(dim=1) / max(qmax, 1)
    if scale_format == "fp16":
        stored_scales = required_scales.to(torch.float16)
        effective_scales = stored_scales.float()
        scale_bytes = stored_scales.numel() * 2
    elif scale_format == "e8m0":
        base_exponent = torch.where(
            required_scales > 0,
            torch.ceil(torch.log2(required_scales.clamp_min(1e-30))),
            torch.zeros_like(required_scales),
        ).clamp(-126, 127)
        exponent_candidates = (
            base_exponent[:, None]
            + torch.tensor([-2.0, -1.0, 0.0, 1.0])[None, :]
        ).clamp(-126, 127)
        scale_candidates = torch.pow(2.0, exponent_candidates)
        q_candidates = torch.round(
            groups[:, None, :] / scale_candidates[:, :, None]
        ).clamp(-qmax, qmax)
        reconstruction_candidates = q_candidates * scale_candidates[:, :, None]
        candidate_errors = (reconstruction_candidates - groups[:, None, :]).square().sum(dim=2)
        best_indices = candidate_errors.argmin(dim=1)
        row_indices = torch.arange(groups.shape[0])
        exponent = exponent_candidates[row_indices, best_indices]
        exponent = torch.where(required_scales > 0, exponent, torch.zeros_like(exponent))
        effective_scales = torch.pow(2.0, exponent)
        exponent_codes = (exponent.to(torch.int16) + 127).to(torch.uint8)
        stored_scales = exponent_codes
        scale_bytes = stored_scales.numel()
    else:
        raise ValueError(f"unsupported residual scale format: {scale_format}")
    effective_scales = torch.where(effective_scales > 0, effective_scales, torch.ones_like(effective_scales))
    q = torch.round(groups / effective_scales[:, None]).clamp(-qmax, qmax)
    reconstructed = (q * effective_scales[:, None]).reshape_as(residual)
    raw_codes = pack_signed_codes(q, bits, qmax)
    compressed_codes = zlib.compress(raw_codes, level=9)
    entropy_coded = len(compressed_codes) < len(raw_codes)
    code_bytes = len(compressed_codes) if entropy_coded else len(raw_codes)
    raw_scale_payload = (
        bytes(stored_scales.contiguous().view(torch.uint8).tolist())
        if scale_format == "fp16" else bytes(stored_scales.tolist())
    )
    compressed_scales = zlib.compress(raw_scale_payload, level=9)
    scale_entropy_coded = len(compressed_scales) < len(raw_scale_payload)
    scale_bytes = len(compressed_scales) if scale_entropy_coded else len(raw_scale_payload)
    return reconstructed, code_bytes + scale_bytes, {
        "scale_groups": stored_scales.numel(),
        "code_bytes": code_bytes,
        "raw_code_bytes": len(raw_codes),
        "scale_bytes": scale_bytes,
        "raw_scale_bytes": len(raw_scale_payload),
        "scale_format": scale_format,
        "entropy_coded": entropy_coded,
        "scale_entropy_coded": scale_entropy_coded,
    }


def quantize_e2m1_residual(residual: torch.Tensor) -> tuple[torch.Tensor, int, dict]:
    # MXFP4 E2M1 codebook with one E8M0 power-of-two scale per 32 values.
    codebook = torch.tensor(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
          0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0],
        dtype=torch.float32,
    )
    boundaries = (codebook[:-1] + codebook[1:]) * 0.5
    flat = residual.float().reshape(-1)
    groups = flat.reshape(-1, 32)
    required_scales = groups.abs().amax(dim=1) / 6.0
    base_exponent = torch.where(
        required_scales > 0,
        torch.ceil(torch.log2(required_scales.clamp_min(1e-30))),
        torch.zeros_like(required_scales),
    ).clamp(-126, 127)
    exponent_candidates = (
        base_exponent[:, None]
        + torch.tensor([-2.0, -1.0, 0.0, 1.0])[None, :]
    ).clamp(-126, 127)
    scale_candidates = torch.pow(2.0, exponent_candidates)
    normalized_candidates = groups[:, None, :] / scale_candidates[:, :, None]
    codes_candidates = torch.bucketize(normalized_candidates.contiguous(), boundaries)
    recon_candidates = codebook[codes_candidates] * scale_candidates[:, :, None]
    candidate_errors = (recon_candidates - groups[:, None, :]).square().sum(dim=2)
    best_indices = candidate_errors.argmin(dim=1)
    row_indices = torch.arange(groups.shape[0])
    exponent = exponent_candidates[row_indices, best_indices]
    exponent = torch.where(required_scales > 0, exponent, torch.zeros_like(exponent))
    scales = torch.pow(2.0, exponent)
    codes = codes_candidates[row_indices, best_indices]
    reconstructed = (codebook[codes] * scales[:, None]).reshape_as(residual)
    raw_codes = pack_signed_codes(codes, 4, 0)
    compressed_codes = zlib.compress(raw_codes, level=9)
    code_entropy_coded = len(compressed_codes) < len(raw_codes)
    code_bytes = len(compressed_codes) if code_entropy_coded else len(raw_codes)
    raw_scale_payload = bytes((exponent.to(torch.int16) + 127).to(torch.uint8).tolist())
    compressed_scales = zlib.compress(raw_scale_payload, level=9)
    scale_entropy_coded = len(compressed_scales) < len(raw_scale_payload)
    scale_bytes = len(compressed_scales) if scale_entropy_coded else len(raw_scale_payload)
    return reconstructed, code_bytes + scale_bytes, {
        "format": "e2m1_mxfp4",
        "scale_format": "e8m0",
        "code_bytes": code_bytes,
        "raw_code_bytes": len(raw_codes),
        "scale_bytes": scale_bytes,
        "raw_scale_bytes": len(raw_scale_payload),
        "scale_entropy_coded": scale_entropy_coded,
        "entropy_coded": code_entropy_coded,
    }


def quantize_sparse_residual(
    residual: torch.Tensor,
    bits: int,
    scale_format: str,
    keep_fraction: float,
) -> tuple[torch.Tensor, int, dict]:
    qmax = (1 << (bits - 1)) - 1
    flat = residual.float().reshape(-1)
    groups = flat.reshape(-1, 32)
    keep_count = max(1, min(32, math.ceil(32 * keep_fraction)))
    indices = torch.topk(groups.abs(), keep_count, dim=1, sorted=False).indices
    selected = groups.gather(1, indices)
    required_scales = selected.abs().amax(dim=1) / max(qmax, 1)
    if scale_format == "fp16":
        stored_scales = required_scales.to(torch.float16)
        effective_scales = stored_scales.float()
        scale_bytes = stored_scales.numel() * 2
    elif scale_format == "e8m0":
        exponent = torch.where(
            required_scales > 0,
            torch.ceil(torch.log2(required_scales.clamp_min(1e-30))),
            torch.zeros_like(required_scales),
        ).clamp(-126, 127)
        stored_scales = (exponent.to(torch.int16) + 127).to(torch.uint8)
        effective_scales = torch.pow(2.0, exponent)
        scale_bytes = stored_scales.numel()
    else:
        raise ValueError(f"unsupported residual scale format: {scale_format}")
    effective_scales = torch.where(effective_scales > 0, effective_scales, torch.ones_like(effective_scales))
    q = torch.round(selected / effective_scales[:, None]).clamp(-qmax, qmax)
    reconstructed_groups = torch.zeros_like(groups)
    reconstructed_groups.scatter_(1, indices, q * effective_scales[:, None])
    reconstructed = reconstructed_groups.reshape_as(residual)

    raw_codes = pack_signed_codes(q, bits, qmax)
    compressed_codes = zlib.compress(raw_codes, level=9)
    code_bytes = min(len(raw_codes), len(compressed_codes))
    code_entropy_coded = len(compressed_codes) < len(raw_codes)
    if keep_count == 32:
        index_bytes = 0
        index_entropy_coded = False
    else:
        raw_indices = pack_signed_codes(indices, 5, 0)
        compressed_indices = zlib.compress(raw_indices, level=9)
        index_bytes = min(len(raw_indices), len(compressed_indices))
        index_entropy_coded = len(compressed_indices) < len(raw_indices)
    raw_scale_payload = (
        bytes(stored_scales.contiguous().view(torch.uint8).tolist())
        if scale_format == "fp16" else bytes(stored_scales.tolist())
    )
    compressed_scales = zlib.compress(raw_scale_payload, level=9)
    scale_entropy_coded = len(compressed_scales) < len(raw_scale_payload)
    scale_bytes = len(compressed_scales) if scale_entropy_coded else len(raw_scale_payload)
    total_bytes = code_bytes + index_bytes + scale_bytes
    return reconstructed, total_bytes, {
        "sparse": True,
        "keep_fraction": keep_count / 32,
        "values_per_group": keep_count,
        "groups": groups.shape[0],
        "code_bytes": code_bytes,
        "code_entropy_coded": code_entropy_coded,
        "index_bytes": index_bytes,
        "scale_bytes": scale_bytes,
        "raw_scale_bytes": len(raw_scale_payload),
        "scale_format": scale_format,
        "scale_entropy_coded": scale_entropy_coded,
        "index_entropy_coded": index_entropy_coded,
    }


_POLY_FEATURE_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def poly_features(n: int, degree: int) -> torch.Tensor:
    key = (n, degree)
    cached = _POLY_FEATURE_CACHE.get(key)
    if cached is not None:
        return cached
    axis = torch.linspace(-1.0, 1.0, n)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    terms = []
    for total in range(degree + 1):
        for py in range(total + 1):
            px = total - py
            terms.append((x ** px) * (y ** py))
    features = torch.stack([t.reshape(-1) for t in terms], dim=1)
    _POLY_FEATURE_CACHE[key] = features
    return features


def fit_poly(weight: torch.Tensor, degree: int) -> tuple[torch.Tensor, int]:
    features = poly_features(weight.shape[0], degree)
    coeff = torch.linalg.lstsq(features, weight.reshape(-1, 1)).solution
    stored_coeff = coeff.to(torch.float16)
    estimate = (features @ stored_coeff.float()).reshape_as(weight)
    return estimate, stored_coeff.numel() * 2


def fit_piecewise_polynomial(
    weight: torch.Tensor, grid: int, degree: int
) -> tuple[torch.Tensor, int]:
    n = weight.shape[0]
    if n % grid:
        raise ValueError("tile size must be divisible by piecewise grid")
    block_size = n // grid
    features = poly_features(block_size, degree)
    approximation = torch.zeros_like(weight)
    parameter_count = 0
    for block_row in range(grid):
        for block_col in range(grid):
            row_start = block_row * block_size
            col_start = block_col * block_size
            block = weight[row_start:row_start + block_size, col_start:col_start + block_size]
            coeff = torch.linalg.lstsq(features, block.reshape(-1, 1)).solution.to(torch.float16)
            approximation[row_start:row_start + block_size, col_start:col_start + block_size] = (
                features @ coeff.float()
            ).reshape(block_size, block_size)
            parameter_count += coeff.numel()
    return approximation, parameter_count * 2


def fit_additive(weight: torch.Tensor) -> tuple[torch.Tensor, int]:
    mean = weight.mean().to(torch.float16).float()
    row = (weight.mean(dim=1) - mean).to(torch.float16).float()
    col = (weight.mean(dim=0) - mean).to(torch.float16).float()
    estimate = row[:, None] + col[None, :] + mean
    return estimate, (row.numel() + col.numel() + 1) * 2


def fit_svd(weight: torch.Tensor, rank: int, factors=None) -> tuple[torch.Tensor, int]:
    u, s, vh = factors if factors is not None else torch.linalg.svd(weight, full_matrices=False)
    root = s[:rank].clamp_min(0).sqrt()
    left = (u[:, :rank] * root[None, :]).to(torch.float16).float()
    right = (root[:, None] * vh[:rank, :]).to(torch.float16).float()
    estimate = left @ right
    return estimate, rank * (weight.shape[0] + weight.shape[1]) * 2


def fit_svd_polynomial_factors(
    weight: torch.Tensor, rank: int, degree: int, factors=None
) -> tuple[torch.Tensor, int]:
    u, singular, vh = factors if factors is not None else torch.linalg.svd(weight, full_matrices=False)
    n = weight.shape[0]
    axis = torch.linspace(-1.0, 1.0, n)
    basis = torch.stack([axis ** power for power in range(degree + 1)], dim=1)
    left_coefficients = []
    right_coefficients = []
    for component in range(rank):
        root = singular[component].clamp_min(0).sqrt()
        left = u[:, component] * root
        right = vh[component, :] * root
        left_coefficients.append(torch.linalg.lstsq(basis, left[:, None]).solution[:, 0])
        right_coefficients.append(torch.linalg.lstsq(basis, right[:, None]).solution[:, 0])
    left_coefficients = torch.stack(left_coefficients, dim=1).to(torch.float16).float()
    right_coefficients = torch.stack(right_coefficients, dim=1).to(torch.float16).float()
    left_factors = basis @ left_coefficients
    right_factors = basis @ right_coefficients
    approximation = left_factors @ right_factors.T
    stored_parameters = 2 * rank * (degree + 1)
    return approximation, stored_parameters * 2


def fit_clusters(weight: torch.Tensor, clusters: int) -> tuple[torch.Tensor, int]:
    values = weight.reshape(-1)
    # Deterministic quantile initialization; Lloyd updates are small and bounded.
    sorted_values = values.sort().values
    positions = torch.linspace(0, values.numel() - 1, clusters).round().long()
    centers = sorted_values[positions].clone()
    for _ in range(16):
        assignment = (values[:, None] - centers[None, :]).abs().argmin(dim=1)
        sums = torch.zeros_like(centers)
        counts = torch.zeros_like(centers)
        sums.scatter_add_(0, assignment, values)
        counts.scatter_add_(0, assignment, torch.ones_like(values))
        updated = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
        if torch.equal(updated, centers):
            break
        centers = updated
    assignment = (values[:, None] - centers[None, :]).abs().argmin(dim=1)
    stored_centers = centers.to(torch.float16).float()
    estimate = stored_centers[assignment].reshape_as(weight)
    label_bits = math.ceil(math.log2(clusters))
    labels = pack_signed_codes(assignment, label_bits, 0)
    packed_labels = zlib.compress(labels, level=9)
    label_bytes = min(len(labels), len(packed_labels))
    metadata = clusters * 2 + label_bytes
    return estimate, metadata


def fit_vector_clusters(weight: torch.Tensor, clusters: int, axis: str) -> tuple[torch.Tensor, int]:
    vectors = weight if axis == "row" else weight.T
    count = vectors.shape[0]
    # Farthest-first initialization avoids random starts and is deterministic.
    centers = [int(torch.argmax(vectors.square().sum(dim=1)))]
    min_distance = (vectors - vectors[centers[0]]).square().sum(dim=1)
    for _ in range(1, clusters):
        next_index = int(torch.argmax(min_distance))
        centers.append(next_index)
        distance = (vectors - vectors[next_index]).square().sum(dim=1)
        min_distance = torch.minimum(min_distance, distance)
    codebook = vectors[centers].clone()
    for _ in range(12):
        distances = torch.cdist(vectors, codebook).square()
        assignment = distances.argmin(dim=1)
        sums = torch.zeros_like(codebook)
        counts = torch.zeros(clusters, dtype=vectors.dtype)
        sums.index_add_(0, assignment, vectors)
        counts.index_add_(0, assignment, torch.ones(count, dtype=vectors.dtype))
        updated = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], codebook)
        if torch.allclose(updated, codebook, atol=1e-7, rtol=1e-6):
            codebook = updated
            break
        codebook = updated
    assignment = torch.cdist(vectors, codebook).argmin(dim=1)
    codebook = codebook.to(torch.float16).float()
    approximation = codebook[assignment]
    if axis == "column":
        approximation = approximation.T
    label_bits = math.ceil(math.log2(clusters))
    labels = pack_signed_codes(assignment, label_bits, 0)
    packed_labels = zlib.compress(labels, level=9)
    label_bytes = min(len(labels), len(packed_labels))
    stored = codebook.numel() * 2 + label_bytes
    return approximation, stored


_DCT_BASIS_CACHE: dict[int, torch.Tensor] = {}


def dct_basis(n: int) -> torch.Tensor:
    cached = _DCT_BASIS_CACHE.get(n)
    if cached is not None:
        return cached
    axis = torch.arange(n, dtype=torch.float32)
    frequency = axis[:, None]
    position = axis[None, :]
    basis = torch.cos(math.pi * (2.0 * position + 1.0) * frequency / (2.0 * n))
    basis[0] *= math.sqrt(1.0 / n)
    basis[1:] *= math.sqrt(2.0 / n)
    _DCT_BASIS_CACHE[n] = basis
    return basis


def fit_dct_sparse(
    weight: torch.Tensor, fraction: float, basis: torch.Tensor | None = None
) -> tuple[torch.Tensor, int]:
    n = weight.shape[0]
    basis = basis if basis is not None else dct_basis(n)
    coeff = basis @ weight @ basis.T
    flat = coeff.reshape(-1)
    keep = max(1, math.ceil(flat.numel() * fraction))
    indices = torch.topk(flat.abs(), keep, sorted=False).indices
    selected = flat[indices].to(torch.float16).float()
    sparse = torch.zeros_like(flat)
    sparse[indices] = selected
    approximation = basis.T @ sparse.reshape(n, n) @ basis
    # Entropy-code the support bitmap when its runs are compressible.
    support = torch.zeros(flat.numel(), dtype=torch.uint8)
    support[indices] = 1
    raw_support = pack_signed_codes(support, 1, 0)
    compressed_support = zlib.compress(raw_support, level=9)
    stored = min(len(raw_support), len(compressed_support)) + keep * 2
    return approximation, stored


def fit_greedy_mixed_sequence(
    weight: torch.Tensor, max_steps: int = 4
) -> tuple[torch.Tensor, int, list[str]]:
    residual = weight.clone()
    total = torch.zeros_like(weight)
    total_bytes = 0
    selected_families: list[str] = []
    for _ in range(max_steps):
        proposals: list[tuple[str, torch.Tensor, int]] = [
            ("row_column_additive", *fit_additive(residual)),
            ("polynomial_2", *fit_poly(residual, 2)),
            ("polynomial_3", *fit_poly(residual, 3)),
            ("row_clusters_4", *fit_vector_clusters(residual, 4, "row")),
            ("column_clusters_4", *fit_vector_clusters(residual, 4, "column")),
            ("dct_sparse_05", *fit_dct_sparse(residual, 0.05)),
        ]
        svd_factors = torch.linalg.svd(residual, full_matrices=False)
        proposals.extend([
            ("svd_rank_1", *fit_svd(residual, 1, svd_factors)),
            ("svd_rank_2", *fit_svd(residual, 2, svd_factors)),
        ])
        current_energy = float(residual.square().sum())
        scored = []
        for family, component, component_bytes in proposals:
            remaining_energy = float((residual - component).square().sum())
            improvement = max(0.0, current_energy - remaining_energy)
            score = improvement / max(component_bytes, 1)
            scored.append((score, family, component, component_bytes))
        score, family, component, component_bytes = max(scored, key=lambda item: item[0])
        if score <= 0.0:
            break
        total.add_(component)
        residual.sub_(component)
        total_bytes += component_bytes + 4
        selected_families.append(family)
    return total, total_bytes, selected_families


def candidates(weight: torch.Tensor) -> list[tuple[str, torch.Tensor, int]]:
    found: list[tuple[str, torch.Tensor, int]] = [("zero_base", torch.zeros_like(weight), 0)]
    found.append(("row_column_additive", *fit_additive(weight)))
    for degree in (1, 2, 3, 4, 5):
        found.append((f"coordinate_polynomial_degree_{degree}", *fit_poly(weight, degree)))
    for grid, degree in ((2, 1), (4, 1), (8, 1), (2, 2), (4, 2)):
        found.append((
            f"piecewise_polynomial_grid_{grid}_degree_{degree}",
            *fit_piecewise_polynomial(weight, grid, degree),
        ))
    for clusters in (4, 8, 16):
        found.append((f"row_clusters_{clusters}", *fit_vector_clusters(weight, clusters, "row")))
        found.append((f"column_clusters_{clusters}", *fit_vector_clusters(weight, clusters, "column")))
    for fraction in (0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 0.95):
        found.append((f"dct_sparse_{fraction:.2f}", *fit_dct_sparse(weight, fraction)))
    factors = torch.linalg.svd(weight, full_matrices=False)
    for rank in SVD_RANKS:
        found.append((f"svd_rank_{rank}", *fit_svd(weight, rank, factors)))
    for rank in (2, 4, 8):
        for degree in (2, 3, 4):
            found.append((
                f"svd{rank}_polynomial_factors_degree_{degree}",
                *fit_svd_polynomial_factors(weight, rank, degree, factors),
            ))
    for clusters in CLUSTERS:
        found.append((f"value_clusters_{clusters}", *fit_clusters(weight, clusters)))
    greedy, greedy_bytes, greedy_families = fit_greedy_mixed_sequence(weight, max_steps=4)
    if greedy_families:
        found.append(("greedy_mixed_" + "_then_".join(greedy_families), greedy, greedy_bytes))

    # Sequential residual fitting: polynomial first, then a low-rank correction;
    # and low-rank first, then a polynomial correction. Every parameter is counted.
    for degree, rank in ((2, 4), (2, 8), (3, 4)):
        poly, poly_bytes = fit_poly(weight, degree)
        correction, correction_bytes = fit_svd(weight - poly, rank)
        found.append((f"poly{degree}_then_svd{rank}", poly + correction, poly_bytes + correction_bytes))
    for rank, degree in ((4, 2), (8, 2), (4, 3)):
        low_rank, low_rank_bytes = fit_svd(weight, rank, factors)
        correction, correction_bytes = fit_poly(weight - low_rank, degree)
        found.append((f"svd{rank}_then_poly{degree}", low_rank + correction, low_rank_bytes + correction_bytes))
    return found


def output_relative_error(x: torch.Tensor, original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    reference = F.linear(x, original)
    actual = F.linear(x, reconstructed)
    return float((actual - reference).norm() / reference.norm().clamp_min(1e-12))


def evaluate_tile(weight: torch.Tensor, x: torch.Tensor) -> dict:
    norm = float(weight.norm().clamp_min(1e-12))
    baseline_bytes = weight.numel() // 2 + weight.numel() // 32
    evaluated = []
    base_candidates = candidates(weight)
    sparse_candidates = []
    for name, base, base_bytes in base_candidates:
        residual = weight - base
        for bits in RESIDUAL_BITS:
          formats = ("none",) if bits == 0 else (("e8m0",) if bits == 1 else SCALE_FORMATS)
          for scale_format in formats:
            residual_hat, residual_bytes, residual_layout = quantize_residual(residual, bits, scale_format)
            reconstructed = base + residual_hat
            weight_error = float((reconstructed - weight).norm()) / norm
            activation_error = output_relative_error(x, weight, reconstructed)
            encoded_bytes = 24 + base_bytes + residual_bytes
            evaluated.append({
                "method": name,
                "residual_bits": bits,
                "scale_format": scale_format,
                "base_bytes": base_bytes,
                "residual_bytes": residual_bytes,
                "residual_layout": residual_layout,
                "encoded_bytes": encoded_bytes,
                "native_mxfp4_bytes": baseline_bytes,
                "ratio_vs_native_mxfp4": baseline_bytes / encoded_bytes,
                "relative_weight_error": weight_error,
                "relative_activation_output_error": activation_error,
                "meets_95pct_accuracy": weight_error <= ERROR_LIMIT and activation_error <= ERROR_LIMIT,
            })
        # Native MXFP4-style residual candidate: 4-bit E2M1 symbols + E8M0 scales.
        e2m1_hat, e2m1_bytes, e2m1_layout = quantize_e2m1_residual(residual)
        e2m1_reconstructed = base + e2m1_hat
        e2m1_weight_error = float((e2m1_reconstructed - weight).norm()) / norm
        e2m1_activation_error = output_relative_error(x, weight, e2m1_reconstructed)
        e2m1_total_bytes = 24 + base_bytes + e2m1_bytes
        evaluated.append({
            "method": name,
            "residual_bits": 4,
            "residual_format": "e2m1_mxfp4",
            "scale_format": "e8m0",
            "base_bytes": base_bytes,
            "residual_bytes": e2m1_bytes,
            "residual_layout": e2m1_layout,
            "encoded_bytes": e2m1_total_bytes,
            "native_mxfp4_bytes": baseline_bytes,
            "ratio_vs_native_mxfp4": baseline_bytes / e2m1_total_bytes,
            "relative_weight_error": e2m1_weight_error,
            "relative_activation_output_error": e2m1_activation_error,
            "meets_95pct_accuracy": e2m1_weight_error <= ERROR_LIMIT and e2m1_activation_error <= ERROR_LIMIT,
        })
        if base_bytes <= baseline_bytes * 0.75:
            sparse_candidates.append((name, base, base_bytes, residual))

    # Run the more expensive sparse correction search only on the eight most
    # promising compact bases, ranked by residual energy relative to base cost.
    sparse_candidates.sort(key=lambda item: float(item[3].norm()) / max(baseline_bytes - item[2], 1))
    for name, base, base_bytes, residual in sparse_candidates[:8]:
        for keep_fraction in (0.125, 0.25, 0.50, 0.75):
            for bits in (2, 3, 4):
                for scale_format in SCALE_FORMATS:
                    residual_hat, residual_bytes, residual_layout = quantize_sparse_residual(
                        residual, bits, scale_format, keep_fraction
                    )
                    reconstructed = base + residual_hat
                    weight_error = float((reconstructed - weight).norm()) / norm
                    activation_error = output_relative_error(x, weight, reconstructed)
                    encoded_bytes = 24 + base_bytes + residual_bytes
                    evaluated.append({
                        "method": name + "_sparse_residual",
                        "residual_bits": bits,
                        "scale_format": scale_format,
                        "base_bytes": base_bytes,
                        "residual_bytes": residual_bytes,
                        "residual_layout": residual_layout,
                        "encoded_bytes": encoded_bytes,
                        "native_mxfp4_bytes": baseline_bytes,
                        "ratio_vs_native_mxfp4": baseline_bytes / encoded_bytes,
                        "relative_weight_error": weight_error,
                        "relative_activation_output_error": activation_error,
                        "meets_95pct_accuracy": weight_error <= ERROR_LIMIT and activation_error <= ERROR_LIMIT,
                    })

    evaluated.append({
        "method": "native_mxfp4_passthrough",
        "residual_bits": 4,
        "residual_format": "native_mxfp4",
        "scale_format": "native",
        "base_bytes": 0,
        "residual_bytes": baseline_bytes,
        "residual_layout": {"format": "native_mxfp4_passthrough"},
        "encoded_bytes": baseline_bytes,
        "native_mxfp4_bytes": baseline_bytes,
        "ratio_vs_native_mxfp4": 1.0,
        "relative_weight_error": 0.0,
        "relative_activation_output_error": 0.0,
        "meets_95pct_accuracy": True,
    })
    valid = [item for item in evaluated if item["meets_95pct_accuracy"]]
    if valid:
        chosen = min(valid, key=lambda item: (item["encoded_bytes"], item["relative_activation_output_error"]))
    else:
        chosen = min(evaluated, key=lambda item: (max(item["relative_weight_error"], item["relative_activation_output_error"]), item["encoded_bytes"]))
    return {
        "selected": chosen,
        "candidate_count": len(evaluated),
        "valid_candidate_count": len(valid),
        "native_mxfp4_bytes": baseline_bytes,
        "candidate_results": sorted(evaluated, key=lambda item: item["encoded_bytes"])[:8],
    }


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    validate_bitpacking()
    path = hf_hub_download(repo_id=REPO, filename=BUNDLE, repo_type="model")
    result = {
        "dataset": REPO,
        "bundle": BUNDLE,
        "tile_size": TILE,
        "tile_sampling": f"{GRID * GRID} evenly distributed tiles per matrix ({GRID}x{GRID} grid); this is a search sample, not full-matrix coverage; column origins align to MXFP4 group boundaries",
        "error_limit": ERROR_LIMIT,
        "residual_bits_tested": list(RESIDUAL_BITS),
        "sparse_residual_keep_fractions": [0.125, 0.25, 0.50, 0.75],
        "residual_scale_formats_tested": list(SCALE_FORMATS),
        "residual_code_stream": "bit-packed codes; zlib level 9 used only when smaller than raw packed bytes; native MXFP4 E2M1 also tested",
        "method_families": ["low_rank_svd", "polynomially_encoded_svd_factors", "row_column_separable", "coordinate_polynomial", "piecewise_coordinate_polynomial", "row_column_vector_clusters", "value_clusters", "sparse_dct_equations", "sequential_residual_fitting", "greedy_mixed_residual_sequence"],
        "selection_rule": "smallest actual encoded representation satisfying both <=5% relative weight error and <=5% relative activation output error",
        "activation_test": f"{BATCH} seeded Gaussian input vectors per tile; preliminary operator test, not a calibration corpus",
        "matrices": [],
    }
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for layer, projection in LAYERS_AND_PROJECTIONS:
            prefix = f"language_model.model.layers.{layer}.block_sparse_moe.experts.0.{projection}"
            pkey, skey = prefix + ".weight_packed", prefix + ".weight_scale"
            if pkey not in keys or skey not in keys:
                raise KeyError(f"missing Kimi tensor pair for {prefix}")
            matrix = decode_mxfp4(f.get_tensor(pkey), f.get_tensor(skey)).float().contiguous()
            matrix_result = {
                "layer": layer,
                "projection": projection,
                "source_shape": list(matrix.shape),
                "tile_size": TILE,
                "tiles": [],
            }
            if GRID == 1:
                row_starts = [((matrix.shape[0] - TILE) // (2 * TILE)) * TILE]
                col_starts = [(((matrix.shape[1] - TILE) // (2 * TILE)) * TILE // 32) * 32]
            else:
                row_starts = torch.linspace(0, matrix.shape[0] - TILE, GRID).round().to(torch.int64).tolist()
                col_starts = (
                    (torch.linspace(0, matrix.shape[1] - TILE, GRID).round().to(torch.int64) // 32) * 32
                ).tolist()
            tile_origins = sorted({(r, c) for r in row_starts for c in col_starts})
            for row, col in tile_origins:
                    tile = matrix[row:row + TILE, col:col + TILE].contiguous()
                    x = torch.randn(BATCH, TILE)
                    report = evaluate_tile(tile, x)
                    selected = report["selected"]
                    matrix_result["tiles"].append({
                        "origin": [row, col],
                        "selected": selected,
                        "candidate_count": report["candidate_count"],
                        "valid_candidate_count": report["valid_candidate_count"],
                        "best_eight_by_size": report["candidate_results"],
                    })
            result["matrices"].append(matrix_result)
            chosen = [tile["selected"] for tile in matrix_result["tiles"]]
            print(json.dumps({
                "matrix": f"layer={layer} projection={projection}",
                "tiles": len(chosen),
                "tiles_meeting_error": sum(x["meets_95pct_accuracy"] for x in chosen),
                "mean_weight_error": sum(x["relative_weight_error"] for x in chosen) / len(chosen),
                "mean_output_error": sum(x["relative_activation_output_error"] for x in chosen) / len(chosen),
                "mean_storage_ratio_vs_native": sum(x["ratio_vs_native_mxfp4"] for x in chosen) / len(chosen),
            }), flush=True)

    all_tiles = [tile for matrix in result["matrices"] for tile in matrix["tiles"]]
    chosen = [tile["selected"] for tile in all_tiles]
    total_encoded = sum(item["encoded_bytes"] for item in chosen)
    total_native = sum(item["native_mxfp4_bytes"] for item in chosen)
    result["summary"] = {
        "matrices_tested": len(result["matrices"]),
        "tiles_tested": len(all_tiles),
        "tiles_meeting_95pct_accuracy": sum(x["meets_95pct_accuracy"] for x in chosen),
        "total_encoded_bytes": total_encoded,
        "total_native_mxfp4_bytes": total_native,
        "overall_storage_ratio_vs_native_mxfp4": total_native / total_encoded,
        "mean_weight_error": sum(x["relative_weight_error"] for x in chosen) / len(chosen),
        "mean_activation_output_error": sum(x["relative_activation_output_error"] for x in chosen) / len(chosen),
        "selected_methods": {
            method: sum(x["method"] == method for x in chosen)
            for method in sorted({x["method"] for x in chosen})
        },
        "selected_residual_bits": {
            str(bits): sum(x["residual_bits"] == bits for x in chosen)
            for bits in RESIDUAL_BITS
        },
        "selected_scale_formats": {
            fmt: sum(x["scale_format"] == fmt for x in chosen)
            for fmt in ("none", *SCALE_FORMATS)
        },
        "entropy_coded_residual_tiles": sum(
            x["residual_layout"].get("entropy_coded", False)
            or x["residual_layout"].get("code_entropy_coded", False)
            or x["residual_layout"].get("index_entropy_coded", False)
            for x in chosen
        ),
        "sparse_residual_tiles": sum(
            x["residual_layout"].get("sparse", False) for x in chosen
        ),
    }
    result_stem = f"kimi_tile_mixed_search{RESULT_SUFFIX}"
    Path(f"{result_stem}_results.json").write_text(json.dumps(result, indent=2))
    lines = [
        "# MORPH — tile-local mixed equation search on real Kimi K3.1 weights",
        "",
        f"Tested {len(all_tiles)} independent {TILE}×{TILE} tiles from {len(result['matrices'])} real expert matrices.",
        "Each tile independently chooses the smallest representation meeting both 95% relative reconstruction accuracy and 95% activation-output accuracy.",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Tiles meeting both error limits | {result['summary']['tiles_meeting_95pct_accuracy']}/{len(all_tiles)} |",
        f"| Encoded bytes | {total_encoded:,} |",
        f"| Native MXFP4 bytes | {total_native:,} |",
        f"| Storage ratio vs native MXFP4 | {total_native / total_encoded:.3f}× |",
        f"| Mean relative weight error | {result['summary']['mean_weight_error']:.3%} |",
        f"| Mean activation-output error | {result['summary']['mean_activation_output_error']:.3%} |",
        "",
        "## Selected methods",
        "",
        "| Method | Tile count |",
        "|---|---:|",
    ]
    for method, count in result["summary"]["selected_methods"].items():
        lines.append(f"| {method} | {count} |")
    lines.extend(["", "## Selected residual precision", "", "| Bits | Tile count |", "|---:|---:|"])
    for bits, count in result["summary"]["selected_residual_bits"].items():
        lines.append(f"| {bits} | {count} |")
    lines.extend(["", "## Selected scale format", "", "| Format | Tile count |", "|---|---:|"])
    for fmt, count in result["summary"]["selected_scale_formats"].items():
        lines.append(f"| {fmt} | {count} |")
    lines.extend(["", "Detailed per-tile candidates and error metrics are in the JSON artifact.", ""])
    Path(f"{result_stem}_results.md").write_text("\n".join(lines))
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
