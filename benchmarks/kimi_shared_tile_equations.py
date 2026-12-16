"""Shared matrix-wide equations over 64x64 tile polynomial representations.

The tile residual remains MXFP4 E2M1 + E8M0. Local polynomial coefficient
fields are modeled by shared low-degree equations over tile-grid coordinates;
per-tile coefficient deltas preserve reconstruction accuracy.
"""
from __future__ import annotations

import json
import math
import os
import struct
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from kimi_real_weights import BUNDLE, REPO, decode_mxfp4

TILE = 64
ERROR_LIMIT = 0.03
TILE_LIMIT = 0.03
SEED = 20261216
GLOBAL_DEGREES = tuple(range(7))
LOCAL_DEGREES = tuple(range(6))


def poly_basis(n: int, degree: int) -> torch.Tensor:
    axis = torch.linspace(-1.0, 1.0, n, dtype=torch.float64)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    terms = []
    for total in range(degree + 1):
        for py in range(total + 1):
            px = total - py
            terms.append((x ** px) * (y ** py))
    return torch.stack([v.reshape(-1) for v in terms], dim=1)


def grid_basis(rows: int, cols: int, degree: int, positions: torch.Tensor) -> torch.Tensor:
    y = torch.linspace(-1.0, 1.0, rows, dtype=torch.float64)[positions[:, 0]]
    x = torch.linspace(-1.0, 1.0, cols, dtype=torch.float64)[positions[:, 1]]
    terms = []
    for total in range(degree + 1):
        for py in range(total + 1):
            px = total - py
            terms.append((x ** px) * (y ** py))
    return torch.stack(terms, dim=1)


def pack_nibbles(codes: torch.Tensor) -> bytes:
    flat = codes.reshape(-1).to(torch.uint8).cpu()
    if flat.numel() % 2:
        flat = torch.cat((flat, torch.zeros(1, dtype=torch.uint8)))
    packed = flat[0::2] | (flat[1::2] << 4)
    return bytes(packed.tolist())


def quantize_e2m1(residual: torch.Tensor) -> tuple[torch.Tensor, bytes, float]:
    # Sorted E2M1 magnitudes/signs; signed zero shares the zero code.
    codebook = torch.tensor(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
          0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0],
        dtype=torch.float32,
    )
    groups = residual.float().reshape(-1, 32)
    maxv = groups.abs().amax(dim=1)
    base = torch.where(maxv > 0, torch.ceil(torch.log2((maxv / 6.0).clamp_min(1e-30))),
                       torch.zeros_like(maxv)).clamp(-126, 127)
    exponents = (base[:, None] + torch.tensor([-2., -1., 0., 1.])[None, :]).clamp(-126, 127)
    scales = torch.pow(2.0, exponents)
    normed = groups[:, None, :] / scales[:, :, None]
    boundaries = (codebook[:-1] + codebook[1:]) * 0.5
    codes_all = torch.bucketize(normed.contiguous(), boundaries)
    recon_all = codebook[codes_all] * scales[:, :, None]
    errors = (recon_all - groups[:, None, :]).square().sum(dim=2)
    best = errors.argmin(dim=1)
    chosen_exp = exponents[torch.arange(groups.shape[0]), best]
    chosen_exp = torch.where(maxv > 0, chosen_exp, torch.zeros_like(chosen_exp))
    chosen_codes = codes_all[torch.arange(groups.shape[0]), best]
    reconstructed = (codebook[chosen_codes] * torch.pow(2.0, chosen_exp)[:, None]).reshape_as(residual)
    payload = pack_nibbles(chosen_codes) + bytes((chosen_exp.to(torch.int16) + 127).to(torch.uint8).tolist())
    error = float((reconstructed - residual).norm() / residual.norm().clamp_min(1e-12))
    return reconstructed, payload, error




def pack_unsigned_codes(codes: torch.Tensor, bits: int) -> bytes:
    flat = codes.reshape(-1).to(torch.int64)
    positions = torch.arange(flat.numel(), dtype=torch.int64) * bits
    byte_indices = torch.div(positions, 8, rounding_mode="floor")
    offsets = positions.remainder(8)
    packed = torch.zeros((flat.numel() * bits + 7) // 8, dtype=torch.int64)
    packed.scatter_add_(0, byte_indices, (flat << offsets) & 255)
    crossing = offsets + bits > 8
    if bool(crossing.any()):
        packed.scatter_add_(
            0, byte_indices[crossing] + 1,
            flat[crossing] >> (8 - offsets[crossing]),
        )
    return bytes(packed.to(torch.uint8).tolist())


def unpack_unsigned_codes(payload: bytes, count: int, bits: int) -> torch.Tensor:
    packed = torch.tensor(list(payload), dtype=torch.int64)
    positions = torch.arange(count, dtype=torch.int64) * bits
    byte_indices = torch.div(positions, 8, rounding_mode="floor")
    offsets = positions.remainder(8)
    mask = (1 << bits) - 1
    codes = (packed[byte_indices] >> offsets) & mask
    crossing = offsets + bits > 8
    if bool(crossing.any()):
        high = packed[byte_indices[crossing] + 1] << (8 - offsets[crossing])
        codes[crossing] |= high & mask
    return codes


def quantize_signed_residual(residual: torch.Tensor, bits: int) -> tuple[torch.Tensor, bytes]:
    if bits not in (1, 2, 3):
        raise ValueError("signed residual quantizer supports 1, 2, or 3 bits")
    groups = residual.float().reshape(-1, 32)
    if bits == 1:
        means = groups.abs().mean(dim=1)
        base = torch.where(
            means > 0,
            torch.round(torch.log2(means.clamp_min(1e-30))),
            torch.full_like(means, -126.0),
        ).clamp(-126, 127)
        exponent_candidates = (
            base[:, None] + torch.tensor([-2.0, -1.0, 0.0, 1.0])[None, :]
        ).clamp(-126, 127)
        scale_candidates = torch.pow(2.0, exponent_candidates)
        signs = torch.where(groups >= 0, 1.0, -1.0)
        recon_candidates = signs[:, None, :] * scale_candidates[:, :, None]
        errors = (recon_candidates - groups[:, None, :]).square().sum(dim=2)
        best = errors.argmin(dim=1)
        exponent = exponent_candidates[torch.arange(groups.shape[0]), best]
        codes = (groups >= 0).to(torch.int64)
        reconstructed = (
            torch.where(codes == 1, 1.0, -1.0)
            * torch.pow(2.0, exponent)[:, None]
        ).reshape_as(residual)
    else:
        qmax = (1 << (bits - 1)) - 1
        required = groups.abs().amax(dim=1) / qmax
        base = torch.where(
            required > 0,
            torch.ceil(torch.log2(required.clamp_min(1e-30))),
            torch.zeros_like(required),
        ).clamp(-126, 127)
        exponent_candidates = (
            base[:, None] + torch.tensor([-2.0, -1.0, 0.0, 1.0])[None, :]
        ).clamp(-126, 127)
        scale_candidates = torch.pow(2.0, exponent_candidates)
        q_candidates = torch.round(
            groups[:, None, :] / scale_candidates[:, :, None]
        ).clamp(-qmax, qmax)
        recon_candidates = q_candidates * scale_candidates[:, :, None]
        errors = (recon_candidates - groups[:, None, :]).square().sum(dim=2)
        best = errors.argmin(dim=1)
        exponent = exponent_candidates[torch.arange(groups.shape[0]), best]
        q = torch.round(groups / torch.pow(2.0, exponent)[:, None]).clamp(-qmax, qmax)
        codes = (q + qmax).to(torch.int64)
        reconstructed = (q * torch.pow(2.0, exponent)[:, None]).reshape_as(residual)
    payload = (
        pack_unsigned_codes(codes, bits)
        + bytes((exponent.to(torch.int16) + 127).to(torch.uint8).tolist())
    )
    return reconstructed, payload


def decode_signed_residual(payload: bytes, shape: tuple[int, int], bits: int) -> torch.Tensor:
    count = math.prod(shape)
    packed_size = (count * bits + 7) // 8
    scale_count = count // 32
    base_size = packed_size + scale_count
    correction_count = 0
    if len(payload) == base_size:
        base_payload = payload
        correction_offset = base_size
    else:
        if len(payload) < 2 + base_size:
            raise ValueError("invalid signed residual payload length")
        correction_count = struct.unpack_from("<H", payload, 0)[0]
        expected = 2 + base_size + correction_count * 4
        if len(payload) != expected:
            raise ValueError("invalid sparse-correction residual payload length")
        base_payload = payload[2:2 + base_size]
        correction_offset = 2 + base_size
    codes = unpack_unsigned_codes(base_payload[:packed_size], count, bits)
    exponent = torch.tensor(list(base_payload[packed_size:]), dtype=torch.int16) - 127
    scales = torch.pow(2.0, exponent.float()).repeat_interleave(32)
    if bits == 1:
        values = torch.where(codes == 1, 1.0, -1.0)
    else:
        qmax = (1 << (bits - 1)) - 1
        values = (codes - qmax).float()
    reconstructed = (values * scales).reshape(-1)
    if correction_count:
        index_bytes = correction_count * 2
        indices = torch.frombuffer(
            bytearray(payload[correction_offset:correction_offset + index_bytes]),
            dtype=torch.uint16,
        ).clone().long()
        corrections = torch.frombuffer(
            bytearray(payload[correction_offset + index_bytes:]), dtype=torch.float16
        ).clone().float()
        if bool((indices >= count).any()):
            raise ValueError("sparse residual correction index out of range")
        reconstructed.index_add_(0, indices, corrections)
    return reconstructed.reshape(shape)


def quantize_signed_residual_with_corrections(
    residual: torch.Tensor, bits: int, correction_fraction: float
) -> tuple[torch.Tensor, bytes]:
    if not 0.0 < correction_fraction < 1.0:
        raise ValueError("correction_fraction must be between zero and one")
    base_hat, base_payload = quantize_signed_residual(residual, bits)
    flat_error = residual.float().reshape(-1) - base_hat.reshape(-1)
    correction_count = max(1, int(math.ceil(flat_error.numel() * correction_fraction)))
    indices = torch.topk(flat_error.abs(), correction_count, sorted=False).indices
    corrections = flat_error.index_select(0, indices).to(torch.float16)
    restored = base_hat.reshape(-1).clone()
    restored.index_add_(0, indices, corrections.float())
    payload = (
        struct.pack("<H", correction_count)
        + base_payload
        + indices.to(torch.uint16).cpu().contiguous().view(torch.uint8).numpy().tobytes()
        + corrections.cpu().contiguous().view(torch.uint8).numpy().tobytes()
    )
    return restored.reshape_as(residual), payload



def pack_indices12(indices: torch.Tensor) -> bytes:
    values = indices.reshape(-1).to(torch.int64).tolist()
    out = bytearray()
    for i in range(0, len(values), 2):
        a = int(values[i])
        if i + 1 < len(values):
            b = int(values[i + 1])
            out.extend((
                a & 0xFF,
                ((a >> 8) & 0x0F) | ((b & 0x0F) << 4),
                (b >> 4) & 0xFF,
            ))
        else:
            out.extend((a & 0xFF, (a >> 8) & 0x0F))
    return bytes(out)


def unpack_indices12(payload: bytes, count: int) -> torch.Tensor:
    expected = (count * 12 + 7) // 8
    if len(payload) != expected:
        raise ValueError("invalid 12-bit sparse index payload length")
    values = []
    offset = 0
    for _ in range(count // 2):
        b0, b1, b2 = payload[offset:offset + 3]
        offset += 3
        values.append(b0 | ((b1 & 0x0F) << 8))
        values.append((b1 >> 4) | (b2 << 4))
    if count % 2:
        b0, b1 = payload[offset:offset + 2]
        values.append(b0 | ((b1 & 0x0F) << 8))
    return torch.tensor(values, dtype=torch.long)



def pack_delta_indices(indices: torch.Tensor) -> bytes:
    ordered = indices.reshape(-1).to(torch.int64).sort().values.tolist()
    out = bytearray()
    previous = -1
    for value in ordered:
        delta = int(value) - previous
        if delta <= 0:
            raise ValueError("sparse indices must be unique and increasing")
        previous = int(value)
        while delta >= 0x80:
            out.append((delta & 0x7F) | 0x80)
            delta >>= 7
        out.append(delta)
    return bytes(out)


def unpack_delta_indices(payload: bytes, count: int) -> torch.Tensor:
    values = []
    offset = 0
    previous = -1
    for _ in range(count):
        delta = 0
        shift = 0
        while True:
            if offset >= len(payload) or shift > 21:
                raise ValueError("truncated or invalid sparse delta-index stream")
            byte = payload[offset]
            offset += 1
            delta |= (byte & 0x7F) << shift
            if byte < 0x80:
                break
            shift += 7
        if delta <= 0:
            raise ValueError("sparse delta index must be positive")
        previous += delta
        values.append(previous)
    if offset != len(payload):
        raise ValueError("sparse delta-index stream has trailing bytes")
    return torch.tensor(values, dtype=torch.long)


def build_sparse_correction(
    residual: torch.Tensor,
    tile: torch.Tensor,
    base: torch.Tensor,
    quantized: torch.Tensor,
    signed_payload: bytes,
    bits: int,
) -> tuple[torch.Tensor, bytes] | None:
    error = (residual.float() - quantized.float()).reshape(-1)
    _, sorted_indices = torch.sort(error.abs(), descending=True)
    sorted_error = error[sorted_indices]
    correction16 = sorted_error.to(torch.float16)
    correction_rounding = (sorted_error - correction16.float()).square()
    remaining_energy = (
        error.square().sum()
        - torch.cumsum(sorted_error.square() - correction_rounding, dim=0)
    ).clamp_min(0)
    # Leave 20% of the allowed error budget for activation-space deviation.
    target = (TILE_LIMIT * 0.80 * tile.float().norm()).square()
    candidates = torch.nonzero(remaining_energy <= target, as_tuple=False)
    if candidates.numel() == 0:
        return None
    k = int(candidates[0, 0]) + 1
    selected_indices = sorted_indices[:k]
    order = torch.argsort(selected_indices)
    indices = selected_indices[order]
    values16 = error[indices].to(torch.float16)
    corrected = quantized.float().reshape(-1).clone()
    corrected[indices] += values16.float()
    corrected = corrected.reshape(TILE, TILE)
    index_payload = pack_delta_indices(indices)
    value_payload = values16.contiguous().view(torch.uint8).numpy().tobytes()
    payload = (
        bytes([bits]) + struct.pack("<HH", int(indices.numel()), len(index_payload))
        + signed_payload + index_payload + value_payload
    )
    return corrected, payload

def decode_sparse_residual(payload: bytes, shape: tuple[int, int]) -> torch.Tensor:
    if len(payload) < 5:
        raise ValueError("truncated sparse residual payload")
    bits = payload[0]
    count, index_size = struct.unpack_from("<HH", payload, 1)
    values_count = math.prod(shape)
    packed_size = (values_count * bits + 7) // 8
    scale_count = values_count // 32
    base_size = packed_size + scale_count
    value_size = count * 2
    if len(payload) != 5 + base_size + index_size + value_size:
        raise ValueError("sparse residual payload length mismatch")
    base = decode_signed_residual(payload[5:5 + base_size], shape, bits).reshape(-1)
    index_start = 5 + base_size
    indices = unpack_delta_indices(payload[index_start:index_start + index_size], count)
    if bool((indices >= values_count).any()):
        raise ValueError("sparse residual correction index out of range")
    values_start = index_start + index_size
    values = torch.frombuffer(
        bytearray(payload[values_start:]), dtype=torch.float16
    ).clone().float()
    base.index_add_(0, indices, values)
    return base.reshape(shape)

def decode_e2m1(payload: bytes, shape: tuple[int, int]) -> torch.Tensor:
    count = math.prod(shape)
    packed_size = (count + 1) // 2
    if len(payload) != packed_size + count // 32:
        raise ValueError("invalid E2M1 residual payload length")
    packed = torch.tensor(list(payload[:packed_size]), dtype=torch.uint8)
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=1).reshape(-1)[:count].long()
    exponents = torch.tensor(list(payload[packed_size:]), dtype=torch.int16) - 127
    scales = torch.pow(2.0, exponents.float()).repeat_interleave(32)
    codebook = torch.tensor(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
          0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0],
        dtype=torch.float32,
    )
    return (codebook[codes] * scales).reshape(shape)



def validate_residual_codecs() -> None:
    generator = torch.Generator().manual_seed(SEED + 99)
    sample = torch.randn((TILE, TILE), generator=generator)
    for bits in (1, 2, 3):
        codes = torch.randint(0, 1 << bits, (TILE*TILE,), generator=generator)
        packed = pack_unsigned_codes(codes, bits)
        unpacked = unpack_unsigned_codes(packed, TILE*TILE, bits)
        if not torch.equal(codes, unpacked):
            raise AssertionError(f"{bits}-bit pack/unpack round-trip failed")
        reconstructed, payload = quantize_signed_residual(sample, bits)
        decoded = decode_signed_residual(payload, (TILE, TILE), bits)
        if not torch.equal(reconstructed, decoded):
            raise AssertionError(f"{bits}-bit residual codec round-trip failed")
        indices = torch.randperm(TILE*TILE, generator=generator)[:73]
        corrections = torch.randn((73,), generator=generator).to(torch.float16)
        sorted_order = torch.argsort(indices)
        sorted_indices = indices[sorted_order]
        sorted_corrections = corrections[sorted_order]
        index_payload = pack_delta_indices(sorted_indices)
        sparse_payload = (
            bytes([bits]) + struct.pack("<HH", 73, len(index_payload)) + payload
            + index_payload
            + sorted_corrections.contiguous().view(torch.uint8).numpy().tobytes()
        )
        sparse_decoded = decode_sparse_residual(sparse_payload, (TILE, TILE))
        expected = decoded.reshape(-1).clone()
        expected[sorted_indices] += sorted_corrections.float()
        if not torch.equal(sparse_decoded.reshape(-1), expected):
            raise AssertionError(f"{bits}-bit sparse correction codec round-trip failed")
        corrected, corrected_payload = quantize_signed_residual_with_corrections(
            sample, bits, 0.02
        )
        corrected_decoded = decode_signed_residual(corrected_payload, (TILE, TILE), bits)
        if not torch.equal(corrected, corrected_decoded):
            raise AssertionError(f"{bits}-bit sparse-correction codec round-trip failed")
    reconstructed, payload, _ = quantize_e2m1(sample)
    if not torch.equal(reconstructed, decode_e2m1(payload, (TILE, TILE))):
        raise AssertionError("E2M1 residual codec round-trip failed")


def decode_coefficients(
    payload: bytes, tile_positions: torch.Tensor, grid_shape: tuple[int, int]
) -> tuple[list[int], torch.Tensor]:
    if payload[:9] != b"MORPHSHR1":
        raise ValueError("invalid shared coefficient payload magic")
    offset = 9
    tile_count, _global_degree, rows, cols = struct.unpack_from("<IIII", payload, offset)
    offset += 16
    if tile_count != tile_positions.shape[0] or (rows, cols) != grid_shape:
        raise ValueError("shared coefficient payload shape mismatch")
    degrees = list(payload[offset:offset + tile_count])
    offset += tile_count
    coeffs = torch.zeros((tile_count, 21), dtype=torch.float32)
    for local_degree in sorted(set(degrees)):
        active = torch.tensor([i for i, d in enumerate(degrees) if d == local_degree], dtype=torch.long)
        terms = (local_degree + 1) * (local_degree + 2) // 2
        for term in range(terms):
            stored_degree, stored_term, field_degree = struct.unpack_from("<III", payload, offset)
            offset += 12
            if stored_degree != local_degree or stored_term != term:
                raise ValueError("shared coefficient field order mismatch")
            basis = grid_basis(rows, cols, field_degree, tile_positions.index_select(0, active))
            shared_count = basis.shape[1]
            shared_bytes = shared_count * 2
            delta_bytes = active.numel() * 2
            shared = torch.frombuffer(
                bytearray(payload[offset:offset + shared_bytes]), dtype=torch.float16
            ).clone().float()
            offset += shared_bytes
            delta = torch.frombuffer(
                bytearray(payload[offset:offset + delta_bytes]), dtype=torch.float16
            ).clone().float()
            offset += delta_bytes
            coeffs[active, term] = (basis @ shared.double()).float() + delta
    if offset != len(payload):
        raise ValueError("shared coefficient payload has trailing or missing bytes")
    return degrees, coeffs



def decode_tile_residual(
    payload: bytes, shape: tuple[int, int], packed_tile: torch.Tensor, scales_tile: torch.Tensor
) -> torch.Tensor:
    if not payload:
        raise ValueError("empty tile residual payload")
    if payload[:1] == b"E":
        return decode_e2m1(payload[1:], shape)
    if payload[:1] == b"Q":
        bits = payload[1]
        return decode_signed_residual(payload[2:], shape, bits)
    if payload[:1] == b"S":
        return decode_sparse_residual(payload[1:], shape)
    if payload[:1] == b"N":
        packed_size = packed_tile.numel()
        scale_size = scales_tile.numel()
        raw = payload[1:]
        if len(raw) != packed_size + scale_size:
            raise ValueError("invalid native MXFP4 tile payload length")
        restored_packed = torch.frombuffer(
            bytearray(raw[:packed_size]), dtype=torch.uint8
        ).clone().reshape_as(packed_tile)
        restored_scales = torch.frombuffer(
            bytearray(raw[packed_size:]), dtype=torch.uint8
        ).clone().reshape_as(scales_tile)
        restored = decode_mxfp4(restored_packed, restored_scales).float()
        if not torch.equal(restored, decode_mxfp4(packed_tile, scales_tile).float()):
            raise AssertionError("native MXFP4 tile payload failed exact round-trip")
        return restored
    raise ValueError(f"unknown residual encoding tag {payload[:1]!r}")



def decode_shared_residual_factors(payload: bytes) -> tuple[torch.Tensor, torch.Tensor]:
    if payload[:9] != b"MORPHSVD1":
        raise ValueError("invalid shared residual factor payload magic")
    offset = 9
    tile_count, value_count, rank = struct.unpack_from("<III", payload, offset)
    offset += 12
    coeff_bytes = tile_count * rank * 2
    basis_bytes = rank * value_count * 2
    if len(payload) != offset + coeff_bytes + basis_bytes:
        raise ValueError("shared residual factor payload length mismatch")
    coeffs = torch.frombuffer(
        bytearray(payload[offset:offset + coeff_bytes]), dtype=torch.float16
    ).clone().reshape(tile_count, rank)
    offset += coeff_bytes
    basis = torch.frombuffer(
        bytearray(payload[offset:offset + basis_bytes]), dtype=torch.float16
    ).clone().reshape(rank, value_count)
    return coeffs.float(), basis.float()


def relative_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def encode_coefficients(
    coefficients: torch.Tensor,
    degrees: list[int],
    tile_positions: torch.Tensor,
    grid_shape: tuple[int, int],
    global_degree: int,
) -> tuple[bytes, torch.Tensor, dict]:
    """Fit shared equations to each local polynomial coefficient field."""
    rows, cols = grid_shape
    coeff_rebuilt = torch.zeros_like(coefficients, dtype=torch.float32)
    chunks = [b"MORPHSHR1", struct.pack("<IIII", len(degrees), global_degree, rows, cols)]
    chunks.append(bytes(degrees))
    shared_count = 0
    shared_equation_count = 0
    delta_count = 0
    # Coefficients are grouped by local polynomial degree, then by monomial.
    for local_degree in sorted(set(degrees)):
        active = torch.tensor([i for i, d in enumerate(degrees) if d == local_degree], dtype=torch.long)
        positions = tile_positions.index_select(0, active)
        field_degree = global_degree
        while (field_degree + 1) * (field_degree + 2) // 2 > active.numel():
            field_degree -= 1
        basis = grid_basis(rows, cols, field_degree, positions)
        basis_pinv = torch.linalg.pinv(basis)
        term_count = (local_degree + 1) * (local_degree + 2) // 2
        for term in range(term_count):
            target = coefficients[active, term].double()
            fitted = (basis_pinv @ target[:, None])[:, 0]
            fitted16 = fitted.to(torch.float16)
            shared = (basis @ fitted16.double()).float()
            delta16 = (target.float() - shared).to(torch.float16)
            restored = shared + delta16.float()
            coeff_rebuilt[active, term] = restored
            chunks.append(struct.pack("<III", local_degree, term, field_degree))
            chunks.append(fitted16.contiguous().view(torch.uint8).numpy().tobytes())
            chunks.append(delta16.contiguous().view(torch.uint8).numpy().tobytes())
            shared_count += fitted16.numel()
            shared_equation_count += 1
            delta_count += delta16.numel()
    return b"".join(chunks), coeff_rebuilt, {
        "shared_equations": shared_equation_count,
        "shared_equation_parameters": shared_count,
        "tile_coefficient_deltas": delta_count,
        "global_degree": global_degree,
    }



def build_shared_equation_dictionary() -> tuple[torch.Tensor, list[dict]]:
    axis = torch.linspace(-1.0, 1.0, TILE)
    xx, yy = torch.meshgrid(axis, axis, indexing="ij")
    candidates: list[tuple[str, torch.Tensor]] = []

    def add(name: str, values: torch.Tensor) -> None:
        vector = values.float().reshape(-1)
        vector = vector - vector.mean()
        norm = vector.norm()
        if float(norm) > 1e-8:
            candidates.append((name, vector / norm))

    for degree in range(1, 7):
        for px in range(degree + 1):
            py = degree - px
            add(f"poly_x{px}_y{py}", xx.pow(px) * yy.pow(py))

    def chebyshev(n: int, x: torch.Tensor) -> torch.Tensor:
        if n == 0:
            return torch.ones_like(x)
        if n == 1:
            return x
        t0 = torch.ones_like(x)
        t1 = x
        for _ in range(2, n + 1):
            t0, t1 = t1, 2 * x * t1 - t0
        return t1

    cheb = [chebyshev(i, axis) for i in range(7)]
    for i in range(7):
        for j in range(7):
            if i or j:
                add(f"cheb_{i}_{j}", cheb[i][:, None] * cheb[j][None, :])

    trig = (("sin", torch.sin), ("cos", torch.cos))
    for fx in range(1, 9):
        for fy in range(1, 9):
            for sx_name, sx_fn in trig:
                for sy_name, sy_fn in trig:
                    add(
                        f"fourier_{sx_name}{fx}_{sy_name}{fy}",
                        sx_fn(math.pi * fx * (xx + 1.0))
                        * sy_fn(math.pi * fy * (yy + 1.0)),
                    )

    coords = torch.arange(TILE)
    for period in range(2, 11):
        for phase in range(period):
            add(f"mod_row_{period}_{phase}", (coords.remainder(period) == phase)[:, None].expand(TILE, TILE))
            add(f"mod_col_{period}_{phase}", (coords.remainder(period) == phase)[None, :].expand(TILE, TILE))

    centers = torch.linspace(-0.75, 0.75, 4)
    for cx in centers:
        for cy in centers:
            for sigma in (0.2, 0.4, 0.8, 1.6):
                radial = ((xx - cx).square() + (yy - cy).square()) / (2 * sigma * sigma)
                add(f"rbf_{float(cx):+.2f}_{float(cy):+.2f}_{sigma:.1f}", torch.exp(-radial))

    if len(candidates) < 500:
        raise AssertionError(f"equation dictionary only contains {len(candidates)} candidates")
    candidates = candidates[:500]
    names = [{"id": i, "name": name} for i, (name, _) in enumerate(candidates)]
    basis = torch.stack([values for _, values in candidates]).contiguous()
    return basis, names


def discover_shared_equations(
    residual_matrix: torch.Tensor,
    max_equations: int = 32,
    top_candidates: int = 128,
) -> tuple[torch.Tensor, list[dict], list[float], int]:
    basis, metadata = build_shared_equation_dictionary()
    count, value_count = residual_matrix.shape
    flat_index = torch.arange(value_count)
    validation_mask = flat_index.remainder(5) == 0
    train_mask = ~validation_mask
    train_basis = basis[:, train_mask]
    validation_basis = basis[:, validation_mask]
    train_norm = train_basis.square().sum(dim=1).clamp_min(1e-12)
    validation_norm = validation_basis.square().sum(dim=1)

    train_dot = residual_matrix[:, train_mask] @ train_basis.T
    initial_coeff = (train_dot / train_norm[None, :]).to(torch.float16).float()
    validation_dot = residual_matrix[:, validation_mask] @ validation_basis.T
    initial_gain = (
        2 * initial_coeff * validation_dot
        - initial_coeff.square() * validation_norm[None, :]
    ).sum(dim=0)
    top = torch.topk(initial_gain, k=min(top_candidates, basis.shape[0])).indices.tolist()

    current = residual_matrix.clone()
    selected_basis = []
    selected_metadata = []
    selected_gains = []
    for candidate_index in top:
        equation = basis[candidate_index]
        train_equation = equation[train_mask]
        validation_equation = equation[validation_mask]
        coefficient = (
            current[:, train_mask] @ train_equation
        ) / train_norm[candidate_index]
        coefficient = coefficient.to(torch.float16).float()
        validation_dot = current[:, validation_mask] @ validation_equation
        gain = (
            2 * coefficient * validation_dot
            - coefficient.square() * validation_norm[candidate_index]
        ).sum()
        if not torch.isfinite(gain) or float(gain) <= 0:
            continue
        current -= coefficient[:, None] * equation[None, :]
        selected_basis.append(equation)
        selected_metadata.append(metadata[candidate_index])
        selected_gains.append(float(gain))
        if len(selected_basis) >= max_equations:
            break

    if not selected_basis:
        return torch.empty((0, value_count)), [], [], basis.shape[0]
    return torch.stack(selected_basis), selected_metadata, selected_gains, basis.shape[0]


def evaluate_shared_equation_checkpoint(
    equation_basis: torch.Tensor,
    equation_metadata: list[dict],
    residual_matrix: torch.Tensor,
    tile_local_bases: list[torch.Tensor],
    tile_raw_residuals: list[torch.Tensor],
    tile_residuals: list[bytes],
    tile_residual_tensors: list[torch.Tensor],
    tile_degrees: list[int],
    positions: torch.Tensor,
    weight: torch.Tensor,
    validation_x: torch.Tensor,
    local_coeff_z: bytes,
) -> dict:
    count, value_count = residual_matrix.shape
    equation_count = equation_basis.shape[0]
    if equation_count:
        gram = equation_basis @ equation_basis.T
        coefficients = (
            residual_matrix @ equation_basis.T
        ) @ torch.linalg.pinv(gram)
        coefficients16 = coefficients.to(torch.float16)
        shared_matrix = coefficients16.float() @ equation_basis
    else:
        coefficients16 = torch.empty((count, 0), dtype=torch.float16)
        shared_matrix = torch.zeros_like(residual_matrix)

    effective_coefficients = coefficients16.clone()
    matrix_hat = torch.empty_like(weight)
    residual_payloads = []
    native_fallbacks = 0
    shared_tiles = 0
    for index, (tr, tc) in enumerate(positions.tolist()):
        base = tile_local_bases[index]
        original_residual = tile_raw_residuals[index]
        original_tile = weight[tr*TILE:(tr+1)*TILE, tc*TILE:(tc+1)*TILE]
        shared = shared_matrix[index].reshape(TILE, TILE)
        residual_target = original_residual - shared
        residual_hat, residual_payload, _ = quantize_e2m1(residual_target)
        decoded = decode_e2m1(residual_payload, (TILE, TILE))
        candidate_tile = base + shared + decoded
        weight_error = relative_error(candidate_tile, original_tile)
        if weight_error <= TILE_LIMIT:
            generator = torch.Generator().manual_seed(SEED + 500000 + index)
            x = torch.randn((96, TILE), generator=generator)
            activation_error = relative_error(
                F.linear(x, candidate_tile), F.linear(x, original_tile)
            )
        else:
            activation_error = 1.0
        if weight_error <= TILE_LIMIT and activation_error <= TILE_LIMIT:
            tile_hat = candidate_tile
            residual_payloads.append(b"E" + residual_payload)
            shared_tiles += int(equation_count > 0)
        else:
            effective_coefficients[index].zero_()
            tile_hat = base + tile_residual_tensors[index]
            residual_payloads.append(tile_residuals[index])
            native_fallbacks += int(tile_residuals[index][:1] == b"N")
        matrix_hat[tr*TILE:(tr+1)*TILE, tc*TILE:(tc+1)*TILE] = tile_hat

    weight_error = relative_error(matrix_hat, weight)
    activation_error = relative_error(
        F.linear(validation_x, matrix_hat), F.linear(validation_x, weight)
    )
    residual_stream = b"".join(residual_payloads)
    residual_z = zlib.compress(residual_stream, level=9)

    metadata_payload = json.dumps({
        "dictionary_version": 1,
        "tile_shape": [TILE, TILE],
        "equations": equation_metadata,
    }, separators=(",", ":")).encode()
    metadata_z = zlib.compress(metadata_payload, level=9) if metadata_payload else b""
    coeff_payload = (
        b"MORPHEQ1" + struct.pack("<II", count, equation_count)
        + effective_coefficients.contiguous().view(torch.uint8).numpy().tobytes()
    ) if equation_count else b""
    coeff_z = zlib.compress(coeff_payload, level=9) if coeff_payload else b""
    total_payload = (
        b"MORPHSHR2"
        + struct.pack("<IIII", len(local_coeff_z), len(metadata_z), len(coeff_z), len(residual_z))
        + local_coeff_z + metadata_z + coeff_z + residual_z
    )
    return {
        "global_degree": None,
        "shared_residual_rank": 0,
        "weight_error": weight_error,
        "activation_error": activation_error,
        "shared_equation_bytes_zlib": len(metadata_z) + len(coeff_z),
        "shared_residual_factor_bytes_zlib": 0,
        "residual_bytes_zlib": len(residual_z),
        "total_bytes": len(total_payload),
        "shared_meta": {
            "shared_equations": equation_count,
            "shared_equation_parameters": int(effective_coefficients.numel()),
            "tile_coefficient_deltas": sum((d + 1) * (d + 2) // 2 for d in tile_degrees),
        },
        "shared_residual_tiles": shared_tiles,
        "native_exact_fallback_tiles": native_fallbacks,
        "representation": "500-candidate symbolic equations shared across tiles",
        "equation_metadata": equation_metadata,
    }



def build_global_equation_specs() -> list[dict]:
    specs = []
    for degree in range(1, 7):
        for px in range(degree + 1):
            specs.append({"family": "global_polynomial", "px": px, "py": degree - px})
    for px in range(7):
        for py in range(7):
            if px or py:
                specs.append({"family": "global_chebyshev", "px": px, "py": py})
    for fx in range(1, 9):
        for fy in range(1, 9):
            for sx in ("sin", "cos"):
                for sy in ("sin", "cos"):
                    specs.append({
                        "family": "global_fourier",
                        "fx": fx, "fy": fy, "sx": sx, "sy": sy,
                    })
    for period in range(2, 11):
        for phase in range(period):
            specs.append({"family": "global_mod_row", "period": period, "phase": phase})
            specs.append({"family": "global_mod_col", "period": period, "phase": phase})
    centers = (-0.75, -0.25, 0.25, 0.75)
    for cx in centers:
        for cy in centers:
            for sigma in (0.2, 0.4, 0.8, 1.6):
                specs.append({
                    "family": "global_rbf",
                    "cx": cx, "cy": cy, "sigma": sigma,
                })
    if len(specs) < 500:
        raise AssertionError(f"global equation dictionary only has {len(specs)} candidates")
    return specs[:500]


def global_equation_tiles(
    spec: dict, rows: int, cols: int, tile_rows: int, tile_cols: int
) -> torch.Tensor:
    x = torch.linspace(-1.0, 1.0, rows)
    y = torch.linspace(-1.0, 1.0, cols)
    if spec["family"] in ("global_mod_row", "global_mod_col"):
        if spec["family"] == "global_mod_row":
            row_values = (torch.arange(rows).remainder(spec["period"]) == spec["phase"]).float()
            values = row_values[:, None].expand(rows, cols)
        else:
            col_values = (torch.arange(cols).remainder(spec["period"]) == spec["phase"]).float()
            values = col_values[None, :].expand(rows, cols)
    else:
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        family = spec["family"]
        if family == "global_polynomial":
            values = xx.pow(spec["px"]) * yy.pow(spec["py"])
        elif family == "global_chebyshev":
            def cheb(n: int, z: torch.Tensor) -> torch.Tensor:
                if n == 0:
                    return torch.ones_like(z)
                if n == 1:
                    return z
                t0 = torch.ones_like(z)
                t1 = z
                for _ in range(2, n + 1):
                    t0, t1 = t1, 2 * z * t1 - t0
                return t1
            values = cheb(spec["px"], xx) * cheb(spec["py"], yy)
        elif family == "global_fourier":
            sx = torch.sin if spec["sx"] == "sin" else torch.cos
            sy = torch.sin if spec["sy"] == "sin" else torch.cos
            values = sx(math.pi * spec["fx"] * (xx + 1.0)) * sy(
                math.pi * spec["fy"] * (yy + 1.0)
            )
        elif family == "global_rbf":
            radial = (
                (xx - spec["cx"]).square() + (yy - spec["cy"]).square()
            ) / (2 * spec["sigma"] * spec["sigma"])
            values = torch.exp(-radial)
        else:
            raise ValueError(f"unknown global equation family {family}")
    tiled = (
        values.reshape(tile_rows, TILE, tile_cols, TILE)
        .permute(0, 2, 1, 3)
        .reshape(tile_rows * tile_cols, TILE * TILE)
        .float()
    )
    return tiled - tiled.mean(dim=1, keepdim=True)



def global_equation_tiles_subset(
    spec: dict, positions: torch.Tensor, rows: int, cols: int
) -> torch.Tensor:
    local = torch.arange(TILE)
    row_indices = positions[:, 0, None] * TILE + local[None, :]
    col_indices = positions[:, 1, None] * TILE + local[None, :]
    xx = (2.0 * row_indices.float() / (rows - 1) - 1.0)[:, :, None]
    yy = (2.0 * col_indices.float() / (cols - 1) - 1.0)[:, None, :]
    family = spec["family"]
    if family == "global_mod_row":
        values = (
            row_indices.remainder(spec["period"]) == spec["phase"]
        ).float()[:, :, None].expand(-1, -1, TILE)
    elif family == "global_mod_col":
        values = (
            col_indices.remainder(spec["period"]) == spec["phase"]
        ).float()[:, None, :].expand(-1, TILE, -1)
    elif family == "global_polynomial":
        values = xx.pow(spec["px"]) * yy.pow(spec["py"])
    elif family == "global_chebyshev":
        def cheb(n: int, z: torch.Tensor) -> torch.Tensor:
            if n == 0:
                return torch.ones_like(z)
            if n == 1:
                return z
            t0 = torch.ones_like(z)
            t1 = z
            for _ in range(2, n + 1):
                t0, t1 = t1, 2 * z * t1 - t0
            return t1
        values = cheb(spec["px"], xx) * cheb(spec["py"], yy)
    elif family == "global_fourier":
        sx = torch.sin if spec["sx"] == "sin" else torch.cos
        sy = torch.sin if spec["sy"] == "sin" else torch.cos
        values = sx(math.pi * spec["fx"] * (xx + 1.0)) * sy(
            math.pi * spec["fy"] * (yy + 1.0)
        )
    elif family == "global_rbf":
        radial = (
            (xx - spec["cx"]).square() + (yy - spec["cy"]).square()
        ) / (2 * spec["sigma"] * spec["sigma"])
        values = torch.exp(-radial)
    else:
        raise ValueError(f"unknown global equation family {family}")
    tiled = values.reshape(positions.shape[0], TILE * TILE).float()
    return tiled - tiled.mean(dim=1, keepdim=True)


def discover_global_coordinate_equations(
    residual_matrix: torch.Tensor,
    rows: int,
    cols: int,
    tile_rows: int,
    tile_cols: int,
    positions: torch.Tensor,
    max_equations: int = 32,
    top_candidates: int = 128,
    sample_tiles: int = 256,
) -> tuple[list[dict], torch.Tensor, list[float], int]:
    specs = build_global_equation_specs()
    count = residual_matrix.shape[0]
    sample_count = min(sample_tiles, count)
    sample_indices = torch.linspace(0, count - 1, sample_count).round().long().unique()
    sample_positions = positions[sample_indices]
    sample_residual = residual_matrix[sample_indices]

    local = torch.arange(TILE)
    sample_rows = sample_positions[:, 0, None] * TILE + local[None, :]
    sample_cols = sample_positions[:, 1, None] * TILE + local[None, :]
    sample_global_indices = (
        sample_rows[:, :, None] * cols + sample_cols[:, None, :]
    ).reshape(sample_count, TILE*TILE)
    sample_validation = sample_global_indices.remainder(5) == 0
    sample_train = ~sample_validation

    initial_scores = []
    for spec in specs:
        equation = global_equation_tiles_subset(
            spec, sample_positions, rows, cols
        )
        train_norm = (equation.square() * sample_train).sum(dim=1).clamp_min(1e-12)
        train_dot = (sample_residual * equation * sample_train).sum(dim=1)
        coefficient = (train_dot / train_norm).to(torch.float16).float()
        validation_dot = (sample_residual * equation * sample_validation).sum(dim=1)
        validation_norm = (equation.square() * sample_validation).sum(dim=1)
        gain = (
            2 * coefficient * validation_dot
            - coefficient.square() * validation_norm
        ).sum()
        initial_scores.append(float(gain))

    top_indices = sorted(
        range(len(specs)), key=lambda i: initial_scores[i], reverse=True
    )[:top_candidates]
    current_sample = sample_residual.clone()
    selected_specs: list[dict] = []
    selected_gains: list[float] = []
    for candidate_index in top_indices:
        spec = specs[candidate_index]
        equation = global_equation_tiles_subset(
            spec, sample_positions, rows, cols
        )
        train_norm = (equation.square() * sample_train).sum(dim=1).clamp_min(1e-12)
        train_dot = (current_sample * equation * sample_train).sum(dim=1)
        coefficient = (train_dot / train_norm).to(torch.float16).float()
        validation_dot = (current_sample * equation * sample_validation).sum(dim=1)
        validation_norm = (equation.square() * sample_validation).sum(dim=1)
        gain = (
            2 * coefficient * validation_dot
            - coefficient.square() * validation_norm
        ).sum()
        if not torch.isfinite(gain) or float(gain) <= 0:
            continue
        current_sample -= coefficient[:, None] * equation
        selected_specs.append(spec)
        selected_gains.append(float(gain))
        if len(selected_specs) >= max_equations:
            break

    if not selected_specs:
        return [], torch.empty((count, 0), dtype=torch.float16), [], len(specs)

    global_indices = torch.arange(rows * cols).reshape(rows, cols)
    validation_full = global_indices.remainder(5) == 0
    validation_tiles = (
        validation_full.reshape(tile_rows, TILE, tile_cols, TILE)
        .permute(0, 2, 1, 3)
        .reshape(count, TILE*TILE)
    )
    train_full = ~validation_tiles
    current_full = residual_matrix.clone()
    selected_coefficients = []
    for spec in selected_specs:
        equation = global_equation_tiles(spec, rows, cols, tile_rows, tile_cols)
        train_norm = (equation.square() * train_full).sum(dim=1).clamp_min(1e-12)
        train_dot = (current_full * equation * train_full).sum(dim=1)
        coefficient = (train_dot / train_norm).to(torch.float16)
        current_full -= coefficient.float()[:, None] * equation
        selected_coefficients.append(coefficient)
    return (
        selected_specs,
        torch.stack(selected_coefficients, dim=1),
        selected_gains,
        len(specs),
    )

def evaluate_global_equation_checkpoint(
    equation_specs: list[dict],
    equation_coefficients: torch.Tensor,
    tile_local_bases: list[torch.Tensor],
    tile_raw_residuals: list[torch.Tensor],
    tile_residuals: list[bytes],
    tile_residual_tensors: list[torch.Tensor],
    tile_degrees: list[int],
    positions: torch.Tensor,
    weight: torch.Tensor,
    validation_x: torch.Tensor,
    local_coeff_z: bytes,
) -> dict:
    rows, cols = weight.shape
    tile_rows, tile_cols = rows // TILE, cols // TILE
    count = len(tile_local_bases)
    equation_count = len(equation_specs)
    shared_matrix = torch.zeros((count, TILE*TILE), dtype=torch.float32)
    for k, spec in enumerate(equation_specs):
        equation = global_equation_tiles(spec, rows, cols, tile_rows, tile_cols)
        shared_matrix += equation_coefficients[:, k].float()[:, None] * equation

    effective_coefficients = equation_coefficients.clone()
    matrix_hat = torch.empty_like(weight)
    residual_payloads = []
    native_fallbacks = 0
    shared_tiles = 0
    for index, (tr, tc) in enumerate(positions.tolist()):
        base = tile_local_bases[index]
        original_residual = tile_raw_residuals[index]
        original_tile = weight[tr*TILE:(tr+1)*TILE, tc*TILE:(tc+1)*TILE]
        shared = shared_matrix[index].reshape(TILE, TILE)
        residual_target = original_residual - shared
        residual_hat, residual_payload, _ = quantize_e2m1(residual_target)
        decoded = decode_e2m1(residual_payload, (TILE, TILE))
        candidate_tile = base + shared + decoded
        weight_error = relative_error(candidate_tile, original_tile)
        if weight_error <= TILE_LIMIT:
            generator = torch.Generator().manual_seed(SEED + 600000 + index)
            x = torch.randn((96, TILE), generator=generator)
            activation_error = relative_error(
                F.linear(x, candidate_tile), F.linear(x, original_tile)
            )
        else:
            activation_error = 1.0
        if weight_error <= TILE_LIMIT and activation_error <= TILE_LIMIT:
            tile_hat = candidate_tile
            residual_payloads.append(b"E" + residual_payload)
            shared_tiles += 1
        else:
            effective_coefficients[index].zero_()
            tile_hat = base + tile_residual_tensors[index]
            residual_payloads.append(tile_residuals[index])
            native_fallbacks += int(tile_residuals[index][:1] == b"N")
        matrix_hat[tr*TILE:(tr+1)*TILE, tc*TILE:(tc+1)*TILE] = tile_hat

    weight_error = relative_error(matrix_hat, weight)
    activation_error = relative_error(
        F.linear(validation_x, matrix_hat), F.linear(validation_x, weight)
    )
    residual_z = zlib.compress(b"".join(residual_payloads), level=9)
    metadata_payload = json.dumps({
        "dictionary_version": 2,
        "coordinate_system": "global_matrix_normalized_-1_to_1",
        "tile_shape": [TILE, TILE],
        "equations": equation_specs,
    }, separators=(",", ":")).encode()
    metadata_z = zlib.compress(metadata_payload, level=9)
    coeff_payload = (
        b"MORPHEQ2" + struct.pack("<II", count, equation_count)
        + effective_coefficients.contiguous().view(torch.uint8).numpy().tobytes()
    )
    coeff_z = zlib.compress(coeff_payload, level=9)
    total_payload = (
        b"MORPHSHR3"
        + struct.pack("<IIII", len(local_coeff_z), len(metadata_z), len(coeff_z), len(residual_z))
        + local_coeff_z + metadata_z + coeff_z + residual_z
    )
    return {
        "global_degree": None,
        "shared_residual_rank": 0,
        "weight_error": weight_error,
        "activation_error": activation_error,
        "shared_equation_bytes_zlib": len(metadata_z) + len(coeff_z),
        "shared_residual_factor_bytes_zlib": 0,
        "residual_bytes_zlib": len(residual_z),
        "total_bytes": len(total_payload),
        "shared_meta": {
            "shared_equations": equation_count,
            "shared_equation_parameters": int(effective_coefficients.numel()),
            "tile_coefficient_deltas": sum((d + 1) * (d + 2) // 2 for d in tile_degrees),
        },
        "shared_residual_tiles": shared_tiles,
        "native_exact_fallback_tiles": native_fallbacks,
        "representation": "global-coordinate symbolic equations shared across tiles",
        "equation_metadata": equation_specs,
    }



def train_shared_tile_dictionary(
    residual_matrix: torch.Tensor, dictionary_size: int, iterations: int = 5
) -> tuple[torch.Tensor, torch.Tensor]:
    tile_norms = residual_matrix.norm(dim=1).clamp_min(1e-8)
    normalized = residual_matrix / tile_norms[:, None]
    generator = torch.Generator().manual_seed(SEED + 7000 + dictionary_size)
    selected = torch.randperm(normalized.shape[0], generator=generator)[:dictionary_size]
    centers = normalized[selected].clone()
    for _ in range(iterations):
        similarities = normalized @ centers.T
        assignments = similarities.argmax(dim=1)
        sums = torch.zeros_like(centers)
        sums.index_add_(0, assignments, normalized)
        counts = torch.bincount(assignments, minlength=dictionary_size).clamp_min(1)
        centers = F.normalize(sums / counts[:, None], dim=1)
    return centers, tile_norms


def sparse_code_tiles(
    normalized_tiles: torch.Tensor, dictionary: torch.Tensor, terms: int
) -> tuple[torch.Tensor, torch.Tensor]:
    residual = normalized_tiles.clone()
    count = residual.shape[0]
    ids = torch.zeros((count, terms), dtype=torch.uint8)
    coefficients = torch.zeros((count, terms), dtype=torch.float16)
    for term in range(terms):
        similarities = residual @ dictionary.T
        selected = similarities.abs().argmax(dim=1)
        coefficient = similarities[torch.arange(count), selected]
        ids[:, term] = selected.to(torch.uint8)
        coefficients[:, term] = coefficient.to(torch.float16)
        residual -= coefficient[:, None] * dictionary[selected]
    return ids, coefficients


def evaluate_shared_dictionary_checkpoint(
    dictionary: torch.Tensor,
    tile_norms: torch.Tensor,
    ids: torch.Tensor,
    coefficients: torch.Tensor,
    dictionary_size: int,
    terms: int,
    tile_local_bases: list[torch.Tensor],
    tile_raw_residuals: list[torch.Tensor],
    tile_residuals: list[bytes],
    tile_residual_tensors: list[torch.Tensor],
    tile_degrees: list[int],
    positions: torch.Tensor,
    weight: torch.Tensor,
    validation_x: torch.Tensor,
    local_coeff_z: bytes,
) -> dict:
    count = len(tile_local_bases)
    dictionary16 = dictionary.to(torch.float16)
    norms16 = tile_norms.to(torch.float16)
    effective_ids = ids.clone()
    effective_coefficients = coefficients.clone()
    matrix_hat = torch.empty_like(weight)
    residual_payloads = []
    native_fallbacks = 0
    shared_tiles = 0
    for index, (tr, tc) in enumerate(positions.tolist()):
        base = tile_local_bases[index]
        original_residual = tile_raw_residuals[index]
        original_tile = weight[tr*TILE:(tr+1)*TILE, tc*TILE:(tc+1)*TILE]
        shared_unit = torch.zeros(TILE*TILE, dtype=torch.float32)
        for term in range(terms):
            shared_unit += (
                effective_coefficients[index, term].float()
                * dictionary16[effective_ids[index, term].long()].float()
            )
        shared = (norms16[index].float() * shared_unit).reshape(TILE, TILE)
        residual_target = original_residual - shared
        residual_hat, residual_payload, _ = quantize_e2m1(residual_target)
        decoded = decode_e2m1(residual_payload, (TILE, TILE))
        candidate_tile = base + shared + decoded
        weight_error = relative_error(candidate_tile, original_tile)
        if weight_error <= TILE_LIMIT:
            generator = torch.Generator().manual_seed(SEED + 800000 + index)
            x = torch.randn((96, TILE), generator=generator)
            activation_error = relative_error(
                F.linear(x, candidate_tile), F.linear(x, original_tile)
            )
        else:
            activation_error = 1.0
        if weight_error <= TILE_LIMIT and activation_error <= TILE_LIMIT:
            tile_hat = candidate_tile
            residual_payloads.append(b"E" + residual_payload)
            shared_tiles += 1
        else:
            effective_ids[index].zero_()
            effective_coefficients[index].zero_()
            tile_hat = base + tile_residual_tensors[index]
            residual_payloads.append(tile_residuals[index])
            native_fallbacks += int(tile_residuals[index][:1] == b"N")
        matrix_hat[tr*TILE:(tr+1)*TILE, tc*TILE:(tc+1)*TILE] = tile_hat

    weight_error = relative_error(matrix_hat, weight)
    activation_error = relative_error(
        F.linear(validation_x, matrix_hat), F.linear(validation_x, weight)
    )
    dictionary_payload = (
        b"MORPHDIC1" + struct.pack("<II", dictionary_size, TILE*TILE)
        + dictionary16.contiguous().view(torch.uint8).numpy().tobytes()
    )
    codes_payload = (
        b"MORPHCOD1" + struct.pack("<III", count, dictionary_size, terms)
        + norms16.contiguous().view(torch.uint8).numpy().tobytes()
        + effective_ids.contiguous().numpy().tobytes()
        + effective_coefficients.contiguous().view(torch.uint8).numpy().tobytes()
    )
    dictionary_z = zlib.compress(dictionary_payload, level=9)
    codes_z = zlib.compress(codes_payload, level=9)
    residual_z = zlib.compress(b"".join(residual_payloads), level=9)
    metadata_payload = json.dumps({
        "dictionary_version": 1,
        "method": "spherical_kmeans_plus_orthogonal_matching_pursuit",
        "dictionary_size": dictionary_size,
        "terms_per_tile": terms,
        "tile_shape": [TILE, TILE],
    }, separators=(",", ":")).encode()
    metadata_z = zlib.compress(metadata_payload, level=9)
    total_payload = (
        b"MORPHDICT2"
        + struct.pack("<IIIII", len(local_coeff_z), len(metadata_z), len(dictionary_z), len(codes_z), len(residual_z))
        + local_coeff_z + metadata_z + dictionary_z + codes_z + residual_z
    )
    return {
        "global_degree": None,
        "shared_residual_rank": 0,
        "weight_error": weight_error,
        "activation_error": activation_error,
        "shared_equation_bytes_zlib": len(metadata_z) + len(codes_z),
        "shared_residual_factor_bytes_zlib": len(dictionary_z),
        "residual_bytes_zlib": len(residual_z),
        "total_bytes": len(total_payload),
        "shared_meta": {
            "shared_equations": dictionary_size,
            "shared_equation_parameters": int(effective_coefficients.numel()),
            "tile_coefficient_deltas": sum((d + 1) * (d + 2) // 2 for d in tile_degrees),
        },
        "shared_residual_tiles": shared_tiles,
        "native_exact_fallback_tiles": native_fallbacks,
        "representation": f"shared learned dictionary K={dictionary_size}, M={terms}",
        "equation_metadata": [],
        "dictionary_size": dictionary_size,
        "dictionary_terms_per_tile": terms,
    }


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    validate_residual_codecs()
    path = hf_hub_download(repo_id=REPO, filename=BUNDLE, repo_type="model")
    prefix = "language_model.model.layers.1.block_sparse_moe.experts.0.w1"
    with safe_open(path, framework="pt", device="cpu") as f:
        packed = f.get_tensor(prefix + ".weight_packed").contiguous()
        scales = f.get_tensor(prefix + ".weight_scale").contiguous()
        weight = decode_mxfp4(packed, scales).float().contiguous()

    rows, cols = weight.shape
    if rows % TILE or cols % TILE:
        raise RuntimeError(f"matrix {tuple(weight.shape)} is not divisible by tile size {TILE}")
    tile_rows, tile_cols = rows // TILE, cols // TILE
    positions = torch.tensor([(r, c) for r in range(tile_rows) for c in range(tile_cols)], dtype=torch.long)
    count = positions.shape[0]
    features = {d: poly_basis(TILE, d) for d in LOCAL_DEGREES}
    pseudoinverses = {d: torch.linalg.pinv(features[d]) for d in LOCAL_DEGREES}
    tile_coeffs = torch.zeros((count, 21), dtype=torch.float32)
    tile_degrees: list[int] = []
    tile_residuals: list[bytes] = []
    tile_residual_tensors: list[torch.Tensor] = []
    tile_raw_residuals: list[torch.Tensor] = []
    tile_local_bases: list[torch.Tensor] = []
    tile_reconstructions: list[torch.Tensor] = []
    tile_errors: list[dict] = []

    tile_index = 0
    for tr in range(tile_rows):
        for tc in range(tile_cols):
            tile = weight[tr*TILE:(tr+1)*TILE, tc*TILE:(tc+1)*TILE].contiguous()
            candidates = []
            generator = torch.Generator().manual_seed(SEED + tile_index * 13)
            x = torch.randn((96, TILE), generator=generator)
            for degree in LOCAL_DEGREES:
                design = features[degree]
                coeff = (pseudoinverses[degree] @ tile.reshape(-1, 1).double())[:, 0]
                coeff16 = coeff.to(torch.float16)
                base = (design @ coeff16.double()).reshape(TILE, TILE).float()
                residual = tile - base
                residual_options = []
                e2m1_hat, e2m1_payload, _ = quantize_e2m1(residual)
                residual_options.append((b"E" + e2m1_payload, e2m1_hat, "e2m1"))
                for bits in (1, 2, 3):
                    signed_hat, signed_payload = quantize_signed_residual(residual, bits)
                    tagged = b"Q" + bytes([bits]) + signed_payload
                    residual_options.append((tagged, signed_hat, f"signed_{bits}bit"))
                    sparse = build_sparse_correction(
                        residual, tile, base, signed_hat, signed_payload, bits
                    )
                    if sparse is not None:
                        sparse_hat, sparse_payload = sparse
                        residual_options.append((
                            b"S" + sparse_payload, sparse_hat, f"sparse_{bits}bit"
                        ))
                for tagged_payload, residual_hat, quantizer_name in residual_options:
                    reconstructed = base + residual_hat
                    werr = relative_error(reconstructed, tile)
                    terms = coeff16.numel()
                    encoded = len(zlib.compress(tagged_payload, level=1)) + terms * 2 + 12
                    if werr <= TILE_LIMIT:
                        candidates.append((
                            encoded, degree, coeff16, tagged_payload, residual_hat,
                            reconstructed, werr, quantizer_name
                        ))
            selected = None
            for candidate in sorted(candidates, key=lambda item: item[0]):
                _, degree, coeff16, tagged_payload, residual_hat, reconstructed, werr, quantizer_name = candidate
                oerr = relative_error(F.linear(x, reconstructed), F.linear(x, tile))
                if oerr <= TILE_LIMIT:
                    selected = (degree, coeff16, tagged_payload, residual_hat, reconstructed, werr, oerr, quantizer_name)
                    break
            if selected is not None:
                degree, coeff16, tagged_payload, residual_hat, reconstructed, werr, oerr, quantizer_name = selected
                tile_degrees.append(degree)
                tile_coeffs[tile_index, :coeff16.numel()] = coeff16.float()
                tile_raw_residuals.append((tile - (features[degree] @ coeff16.double()).reshape(TILE, TILE).float()).clone())
                tile_local_bases.append((features[degree] @ coeff16.double()).reshape(TILE, TILE).float())

            else:
                # Exact source-format fallback prevents a difficult tile from
                # forcing the entire matrix over the established error bound.
                degree = 0
                tile_degrees.append(degree)
                tile_packed = packed[tr*TILE:(tr+1)*TILE, tc*TILE//2:(tc+1)*TILE//2].contiguous()
                tile_scales = scales[tr*TILE:(tr+1)*TILE, tc*TILE//32:(tc+1)*TILE//32].contiguous()
                native_payload = (
                    bytes(tile_packed.untyped_storage()) + bytes(tile_scales.untyped_storage())
                )
                tagged_payload = b"N" + native_payload
                tile_raw_residuals.append(tile.clone())
                tile_local_bases.append(torch.zeros_like(tile))
                reconstructed = tile
                werr = 0.0
                oerr = 0.0
            tr_packed = packed[tr*TILE:(tr+1)*TILE, tc*TILE//2:(tc+1)*TILE//2].contiguous()
            tr_scales = scales[tr*TILE:(tr+1)*TILE, tc*TILE//32:(tc+1)*TILE//32].contiguous()
            decoded_residual = decode_tile_residual(tagged_payload, (TILE, TILE), tr_packed, tr_scales)
            if selected is not None and not torch.equal(decoded_residual, residual_hat):
                raise AssertionError("tile residual payload failed exact round-trip")
            tile_residuals.append(tagged_payload)
            tile_residual_tensors.append(decoded_residual)
            tile_reconstructions.append(reconstructed)
            tile_errors.append({"weight": werr, "activation": oerr, "degree": degree})
            tile_index += 1
        if tr % 4 == 0:
            print(json.dumps({"stage": "tile_fit", "tile_row": tr, "tiles_done": tile_index}), flush=True)

    # Shared coefficient-field equations act across the complete tile grid.
    # Each global polynomial predicts a local tile-equation coefficient; only
    # the per-tile coefficient delta is stored when that prediction is imperfect.
    local_coeff_chunks = [bytes(tile_degrees)]
    for index, degree in enumerate(tile_degrees):
        terms = (degree + 1) * (degree + 2) // 2
        local_coeff_chunks.append(
            tile_coeffs[index, :terms].to(torch.float16).contiguous().view(torch.uint8).numpy().tobytes()
        )
    local_coeff_payload = b"".join(local_coeff_chunks)
    local_coeff_z = zlib.compress(local_coeff_payload, level=9)

    local_matrix = torch.empty_like(weight)
    for index, (tr, tc) in enumerate(positions.tolist()):
        degree = tile_degrees[index]
        terms = (degree + 1) * (degree + 2) // 2
        base = (features[degree] @ tile_coeffs[index, :terms].double()).reshape(TILE, TILE).float()
        local_matrix[tr*TILE:(tr+1)*TILE, tc*TILE:(tc+1)*TILE] = base + tile_residual_tensors[index]
    local_werr = relative_error(local_matrix, weight)
    generator = torch.Generator().manual_seed(SEED + 9001)
    validation_x = torch.randn((64, cols), generator=generator)
    local_oerr = relative_error(F.linear(validation_x, local_matrix), F.linear(validation_x, weight))
    local_residual_stream = b"".join(tile_residuals)
    local_residual_z = zlib.compress(local_residual_stream, level=9)
    local_total = (
        b"MORPHLOC1" + struct.pack("<II", len(local_coeff_z), len(local_residual_z))
        + local_coeff_z + local_residual_z
    )
    best = None
    if local_werr <= ERROR_LIMIT and local_oerr <= ERROR_LIMIT:
        best = {
            "global_degree": None,
            "shared_residual_rank": 0,
            "weight_error": local_werr,
            "activation_error": local_oerr,
            "shared_equation_bytes_zlib": len(local_coeff_z),
            "shared_residual_factor_bytes_zlib": 0,
            "residual_bytes_zlib": len(local_residual_z),
            "total_bytes": len(local_total),
            "shared_meta": {
                "shared_equations": 0,
                "shared_equation_parameters": 0,
                "tile_coefficient_deltas": sum((d + 1) * (d + 2) // 2 for d in tile_degrees),
            },
            "shared_residual_tiles": 0,
            "native_exact_fallback_tiles": sum(1 for p in tile_residuals if p[:1] == b"N"),
            "representation": "tile-local equations only",
        }

    for global_degree in GLOBAL_DEGREES:
        coeff_payload, _rebuilt_coeffs, shared_meta = encode_coefficients(
            tile_coeffs, tile_degrees, positions, (tile_rows, tile_cols), global_degree
        )
        decoded_degrees, rebuilt_coeffs = decode_coefficients(
            coeff_payload, positions, (tile_rows, tile_cols)
        )
        if decoded_degrees != tile_degrees:
            raise AssertionError("shared coefficient degree table failed round-trip")
        shared_coeff_z = zlib.compress(coeff_payload, level=9)

        local_bases = []
        current_residuals = []
        for index, (tr, tc) in enumerate(positions.tolist()):
            degree = tile_degrees[index]
            terms = (degree + 1) * (degree + 2) // 2
            base = (features[degree] @ rebuilt_coeffs[index, :terms].double()).reshape(TILE, TILE).float()
            original_tile = weight[tr*TILE:(tr+1)*TILE, tc*TILE:(tc+1)*TILE]
            current_residual = original_tile - base
            local_bases.append(base)
            current_residuals.append(current_residual.reshape(-1))
        current_residual_matrix = torch.stack(current_residuals).float()

        for rank in (0,):
            if rank == 0:
                factor_coeffs = torch.empty((count, 0), dtype=torch.float16)
                factor_basis = torch.empty((0, TILE*TILE), dtype=torch.float16)
                shared_matrix = torch.zeros_like(current_residual_matrix)
            else:
                factor_coeffs = (svd_u[:, :rank] * svd_s[:rank]).to(torch.float16)
                factor_basis = svd_v[:, :rank].T.contiguous().to(torch.float16)
                shared_matrix = factor_coeffs.float() @ factor_basis.float()

            residual_payloads = []
            residual_tensors = []
            matrix_hat = torch.empty_like(weight)
            used_shared = 0
            native_fallbacks = 0
            shared_row_mask: list[bool] = []
            effective_coeffs = factor_coeffs.clone()
            for index, (tr, tc) in enumerate(positions.tolist()):
                degree = tile_degrees[index]
                original_payload = tile_residuals[index]
                original_residual_hat = tile_residual_tensors[index]
                base = local_bases[index]
                original_tile = weight[tr*TILE:(tr+1)*TILE, tc*TILE:(tc+1)*TILE]
                use_shared = rank > 0 and original_payload[:1] != b"N"
                if use_shared:
                    shared_tile = shared_matrix[index].reshape(TILE, TILE)
                    residual_target = current_residual_matrix[index].reshape(TILE, TILE) - shared_tile
                    residual_hat, residual_payload, _ = quantize_e2m1(residual_target)
                    decoded = decode_e2m1(residual_payload, (TILE, TILE))
                    candidate_tile = base + shared_tile + decoded
                    candidate_weight_error = relative_error(candidate_tile, original_tile)
                    gen = torch.Generator().manual_seed(SEED + 700001 + index)
                    x = torch.randn((96, TILE), generator=gen)
                    candidate_output_error = relative_error(
                        F.linear(x, candidate_tile), F.linear(x, original_tile)
                    )
                    if candidate_weight_error <= TILE_LIMIT and candidate_output_error <= TILE_LIMIT:
                        tagged = b"E" + residual_payload
                        residual_hat_used = decoded
                        shared_used = shared_tile
                        used_shared += 1
                        shared_row_mask.append(True)
                    else:
                        tagged = original_payload
                        residual_hat_used = original_residual_hat
                        shared_used = torch.zeros_like(shared_tile)
                        effective_coeffs[index].zero_()
                        native_fallbacks += int(original_payload[:1] == b"N")
                        shared_row_mask.append(False)
                else:
                    tagged = original_payload
                    residual_hat_used = original_residual_hat
                    shared_used = torch.zeros((TILE, TILE), dtype=torch.float32)
                    if original_payload[:1] == b"N":
                        native_fallbacks += 1
                    if rank > 0:
                        effective_coeffs[index].zero_()
                    shared_row_mask.append(False)

                tile_hat = base + shared_used + residual_hat_used
                matrix_hat[tr*TILE:(tr+1)*TILE, tc*TILE:(tc+1)*TILE] = tile_hat
                residual_payloads.append(tagged)
                residual_tensors.append(residual_hat_used)

            weight_error = relative_error(matrix_hat, weight)
            output_error = relative_error(
                F.linear(validation_x, matrix_hat), F.linear(validation_x, weight)
            )
            residual_stream = b"".join(residual_payloads)
            residual_z = zlib.compress(residual_stream, level=9)
            if rank == 0:
                actual_rank = 0
                factor_payload = b""
            else:
                active_columns = effective_coeffs.abs().sum(dim=0) > 0
                actual_rank = int(active_columns.sum())
                stored_coeffs = effective_coeffs[:, active_columns].contiguous()
                stored_basis = factor_basis[active_columns].contiguous()
                if actual_rank == 0:
                    # All proposed shared factors were rejected by the per-tile
                    # error gate. Omit the empty factor stream; torch.frombuffer
                    # cannot decode a zero-length tensor with count=-1.
                    factor_payload = b""
                else:
                    factor_payload = (
                        b"MORPHSVD1" + struct.pack("<III", count, TILE*TILE, actual_rank)
                        + stored_coeffs.view(torch.uint8).numpy().tobytes()
                        + stored_basis.view(torch.uint8).numpy().tobytes()
                    )
                    decoded_factor_coeffs, decoded_factor_basis = decode_shared_residual_factors(factor_payload)
                    if not torch.equal(decoded_factor_coeffs, stored_coeffs.float()):
                        raise AssertionError("shared residual coefficient payload failed round-trip")
                    if not torch.equal(decoded_factor_basis, stored_basis.float()):
                        raise AssertionError("shared residual basis payload failed round-trip")
                    decoded_shared = decoded_factor_coeffs @ decoded_factor_basis
                    for index, active in enumerate(shared_row_mask):
                        expected_shared = shared_matrix[index] if active else torch.zeros_like(shared_matrix[index])
                        if not torch.allclose(decoded_shared[index], expected_shared, atol=1e-5, rtol=1e-5):
                            raise AssertionError("shared residual equation payload changed a tile contribution")
            factor_z = zlib.compress(factor_payload, level=9) if factor_payload else b""
            total_payload = (
                b"MORPHMAT2"
                + struct.pack("<III", len(shared_coeff_z), len(factor_z), len(residual_z))
                + shared_coeff_z + factor_z + residual_z
            )
            total_bytes = len(total_payload)
            print(json.dumps({
                "stage": "shared_equation_trial",
                "global_degree": global_degree,
                "shared_residual_rank": rank,
                "shared_residual_tiles": used_shared,
                "weight_error": weight_error,
                "activation_error": output_error,
                "shared_coefficient_bytes_zlib": len(shared_coeff_z),
                "shared_residual_factor_bytes_zlib": len(factor_z),
                "residual_bytes_zlib": len(residual_z),
                "total_bytes": total_bytes,
                "valid": weight_error <= ERROR_LIMIT and output_error <= ERROR_LIMIT,
            }), flush=True)
            if weight_error <= ERROR_LIMIT and output_error <= ERROR_LIMIT:
                candidate = {
                    "global_degree": global_degree,
                    "shared_residual_rank": actual_rank,
                    "weight_error": weight_error,
                    "activation_error": output_error,
                    "shared_equation_bytes_zlib": len(shared_coeff_z),
                    "shared_residual_factor_bytes_zlib": len(factor_z),
                    "residual_bytes_zlib": len(residual_z),
                    "total_bytes": total_bytes,
                    "shared_meta": {
                        "shared_equations": shared_meta["shared_equations"] + actual_rank,
                        "shared_equation_parameters": (
                            shared_meta["shared_equation_parameters"]
                            + (effective_coeffs[:, active_columns].numel() + factor_basis[active_columns].numel() if rank else 0)
                        ),
                        "tile_coefficient_deltas": shared_meta["tile_coefficient_deltas"],
                    },
                    "shared_residual_tiles": used_shared,
                    "native_exact_fallback_tiles": native_fallbacks,
                    "representation": "shared coefficient-field equations + shared residual basis equations",
                }
                if best is None or total_bytes < best["total_bytes"]:
                    best = candidate

    residual_matrix = torch.stack(tile_raw_residuals).reshape(count, -1).float()
    equation_metadata, equation_coefficients, equation_gains, equation_candidate_count = (
        discover_global_coordinate_equations(
            residual_matrix,
            rows,
            cols,
            rows // TILE,
            cols // TILE,
            positions,
            max_equations=32,
            top_candidates=128,
        )
    )
    print(json.dumps({
        "stage": "global_coordinate_equation_discovery",
        "candidate_count": equation_candidate_count,
        "equations_selected": len(equation_metadata),
        "selected_equations": equation_metadata,
        "validation_gains": equation_gains,
    }), flush=True)
    for equation_count in (1, 2, 4, 8, 16, 32):
        if equation_count > len(equation_metadata):
            continue
        symbolic_candidate = evaluate_global_equation_checkpoint(
            equation_metadata[:equation_count],
            equation_coefficients[:, :equation_count],
            tile_local_bases,
            tile_raw_residuals,
            tile_residuals,
            tile_residual_tensors,
            tile_degrees,
            positions,
            weight,
            validation_x,
            local_coeff_z,
        )
        symbolic_candidate["equation_candidate_count"] = equation_candidate_count
        symbolic_candidate["equation_validation_gains"] = equation_gains[:equation_count]
        print(json.dumps({
            "stage": "global_coordinate_equation_trial",
            "equations": equation_count,
            "weight_error": symbolic_candidate["weight_error"],
            "activation_error": symbolic_candidate["activation_error"],
            "total_bytes": symbolic_candidate["total_bytes"],
            "residual_bytes_zlib": symbolic_candidate["residual_bytes_zlib"],
            "shared_equation_bytes_zlib": symbolic_candidate["shared_equation_bytes_zlib"],
            "valid": (
                symbolic_candidate["weight_error"] <= ERROR_LIMIT
                and symbolic_candidate["activation_error"] <= ERROR_LIMIT
            ),
        }), flush=True)
        if (
            symbolic_candidate["weight_error"] <= ERROR_LIMIT
            and symbolic_candidate["activation_error"] <= ERROR_LIMIT
            and (best is None or symbolic_candidate["total_bytes"] < best["total_bytes"])
        ):
            best = symbolic_candidate

    residual_matrix = torch.stack(tile_raw_residuals).reshape(count, -1).float()
    for dictionary_size in (16, 32, 64):
        dictionary, tile_norms = train_shared_tile_dictionary(
            residual_matrix, dictionary_size, iterations=4
        )
        normalized_tiles = residual_matrix / tile_norms[:, None]
        ids4, coefficients4 = sparse_code_tiles(normalized_tiles, dictionary, terms=4)
        for terms in (1, 2, 4):
            dictionary_candidate = evaluate_shared_dictionary_checkpoint(
                dictionary,
                tile_norms,
                ids4[:, :terms].contiguous(),
                coefficients4[:, :terms].contiguous(),
                dictionary_size,
                terms,
                tile_local_bases,
                tile_raw_residuals,
                tile_residuals,
                tile_residual_tensors,
                tile_degrees,
                positions,
                weight,
                validation_x,
                local_coeff_z,
            )
            dictionary_candidate["equation_candidate_count"] = equation_candidate_count
            print(json.dumps({
                "stage": "shared_dictionary_trial",
                "dictionary_size": dictionary_size,
                "terms_per_tile": terms,
                "weight_error": dictionary_candidate["weight_error"],
                "activation_error": dictionary_candidate["activation_error"],
                "total_bytes": dictionary_candidate["total_bytes"],
                "residual_bytes_zlib": dictionary_candidate["residual_bytes_zlib"],
                "dictionary_bytes_zlib": dictionary_candidate["shared_residual_factor_bytes_zlib"],
                "valid": (
                    dictionary_candidate["weight_error"] <= ERROR_LIMIT
                    and dictionary_candidate["activation_error"] <= ERROR_LIMIT
                ),
            }), flush=True)
            if (
                dictionary_candidate["weight_error"] <= ERROR_LIMIT
                and dictionary_candidate["activation_error"] <= ERROR_LIMIT
                and (best is None or dictionary_candidate["total_bytes"] < best["total_bytes"])
            ):
                best = dictionary_candidate

    if best is None:
        raise RuntimeError("No shared-equation representation met both 5% error limits")
    native = bytes(packed.untyped_storage()) + bytes(scales.untyped_storage())
    native_z = zlib.compress(native, level=9)
    # Include the tile degree table and exact coefficient deltas in shared
    # payload; the shared payload includes all local equation definitions.
    summary = {
        "dataset": REPO,
        "matrix": {"layer": 1, "projection": "w1", "shape": [rows, cols]},
        "tile_shape": [TILE, TILE],
        "tile_grid": [tile_rows, tile_cols],
        "tiles": count,
        "tile_local_mean_weight_error": sum(x["weight"] for x in tile_errors) / count,
        "tile_local_mean_activation_error": sum(x["activation"] for x in tile_errors) / count,
        "tile_local_max_weight_error": max(x["weight"] for x in tile_errors),
        "tile_local_degree_counts": {str(d): tile_degrees.count(d) for d in LOCAL_DEGREES},
        "tile_residual_quantizer_counts": {
            "e2m1": sum(1 for p in tile_residuals if p[:1] == b"E"),
            "signed_1bit": sum(1 for p in tile_residuals if p[:2] == b"Q\x01"),
            "signed_2bit": sum(1 for p in tile_residuals if p[:2] == b"Q\x02"),
            "signed_3bit": sum(1 for p in tile_residuals if p[:2] == b"Q\x03"),
            "sparse_1bit": sum(1 for p in tile_residuals if p[:2] == b"S\x01"),
            "sparse_2bit": sum(1 for p in tile_residuals if p[:2] == b"S\x02"),
            "sparse_3bit": sum(1 for p in tile_residuals if p[:2] == b"S\x03"),
        },
        "native_exact_fallback_tiles": best["native_exact_fallback_tiles"],
        "selected_global_degree": best["global_degree"],
        "selected_shared_residual_rank": best["shared_residual_rank"],
        "shared_residual_tiles": best["shared_residual_tiles"],
        "shared_residual_factor_zlib_bytes": best["shared_residual_factor_bytes_zlib"],
        "selected_representation": best.get("representation", "shared matrix-wide equations"),
        "equation_candidate_count": equation_candidate_count,
        "equations_discovered": len(equation_metadata),
        "selected_equation_metadata": best.get("equation_metadata", []),
        "selected_equation_validation_gains": best.get("equation_validation_gains", []),
        "selected_dictionary_size": best.get("dictionary_size", 0),
        "selected_dictionary_terms_per_tile": best.get("dictionary_terms_per_tile", 0),
        "shared_equations": best["shared_meta"]["shared_equations"],
        "shared_equation_parameters": best["shared_meta"]["shared_equation_parameters"],
        "tile_coefficient_deltas": best["shared_meta"]["tile_coefficient_deltas"],
        "global_weight_error": best["weight_error"],
        "global_activation_error": best["activation_error"],
        "native_mxfp4_raw_bytes": len(native),
        "native_mxfp4_zlib_bytes": len(native_z),
        "local_coefficients_zlib_bytes": len(local_coeff_z),
        "shared_equations_zlib_bytes": best["shared_equation_bytes_zlib"],
        "residual_stream_zlib_bytes": best["residual_bytes_zlib"],
        "morph_total_bytes": best["total_bytes"],
        "ratio_vs_native_raw": len(native) / best["total_bytes"],
        "ratio_vs_native_zlib": len(native_z) / best["total_bytes"],
        "ratio_vs_tile_local_coefficients": len(local_total) / best["total_bytes"],
        "tile_local_coefficients_total_bytes": len(local_total),
        "tile_local_coefficients_weight_error": local_werr,
        "tile_local_coefficients_activation_error": local_oerr,
        "shared_equation_payload_includes_coefficients_and_deltas": True,
        "residual_stream_includes_all_tile_residual_codes_and_scales": True,
        "global_degree_trials": list(GLOBAL_DEGREES),
        "pass": best["weight_error"] <= ERROR_LIMIT and best["activation_error"] <= ERROR_LIMIT,
    }
    Path("kimi_shared_tile_equations.json").write_text(json.dumps(summary, indent=2))
    Path("kimi_shared_tile_equations.md").write_text(
        "# MORPH shared equations across tile representations\n\n"
        + "\n".join(f"- **{k}:** {v}" for k, v in summary.items() if k not in ("dataset", "matrix"))
        + "\n"
    )
    print(json.dumps({"stage": "complete", **summary}), flush=True)


if __name__ == "__main__":
    main()
