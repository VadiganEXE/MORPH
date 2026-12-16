"""Native MXFP4 cross-expert compression experiments on Kimi K3.1.

The workflow runs one 16-bundle sweep at a time to avoid duplicate 25 GB downloads.

Experiments:
  1. One shared vector-quantization codebook across routed experts in a layer.
  2. First-expert base plus modulo-16 nibble deltas and modulo-256 E8M0 deltas.

All source symbols stay in native MXFP4/E8M0 form. FP32 is used only for
measuring VQ distortion, never as the stored source representation.
"""
from __future__ import annotations

import json
import math
import os
import struct
import tempfile
import zlib
from pathlib import Path

import numpy as np
import torch
import zstandard as zstd
from huggingface_hub import hf_hub_download
from safetensors import safe_open

REPO = "AlephFunk/Kimi-K3.1-Pro-expert-slices-0-15"
LAYER = 1
PROJECTION = "w1"
EXPERTS = tuple(range(16))
TILE = 128
CODEBOOK_SIZES = (16, 32, 64, 128, 256)
SEED = 20261216
FP4 = np.asarray(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
ZC = zstd.ZstdCompressor(level=19, threads=0)


def pack_nibbles(codes: np.ndarray) -> bytes:
    flat = np.asarray(codes, dtype=np.uint8).reshape(-1)
    if flat.size & 1:
        flat = np.pad(flat, (0, 1))
    packed = (flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)
    return packed.tobytes()


def unpack_nibbles(packed: np.ndarray) -> np.ndarray:
    p = np.asarray(packed, dtype=np.uint8)
    return np.stack((p & 0x0F, p >> 4), axis=-1).reshape(*p.shape[:-1], -1)


def read_native_expert(expert: int) -> tuple[np.ndarray, np.ndarray]:
    bundle = f"bundles/expert-{expert:02d}.safetensors"
    layer_prefix = f"language_model.model.layers.{LAYER}.block_sparse_moe."
    # Bundles may preserve the original expert index or remap their sole
    # expert to local slot zero. Resolve from actual safetensors keys.
    # Isolate each large bundle in a temporary cache so the runner only needs
    # enough disk for one 1.6 GB bundle at a time.
    with tempfile.TemporaryDirectory(prefix=f"morph-kimi-{expert:02d}-") as cache:
        path = hf_hub_download(
            repo_id=REPO, filename=bundle, repo_type="model", cache_dir=cache
        )
        with safe_open(path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            candidates = (
                layer_prefix + f"experts.{expert}.{PROJECTION}",
                layer_prefix + f"experts.0.{PROJECTION}",
            )
            key = next((candidate for candidate in candidates
                        if candidate + ".weight_packed" in keys
                        and candidate + ".weight_scale" in keys), None)
            if key is None:
                raise KeyError(
                    f"no packed/scale tensor pair for expert {expert}; "
                    f"checked {[x + '.weight_packed' for x in candidates]}"
                )
            packed = f.get_tensor(key + ".weight_packed")[:TILE, : TILE // 2].cpu().numpy().copy()
            scales = f.get_tensor(key + ".weight_scale")[:TILE, : TILE // 32].cpu().numpy().copy()
    if packed.shape != (TILE, TILE // 2) or scales.shape != (TILE, TILE // 32):
        raise ValueError(f"unexpected native shapes for expert {expert}: {packed.shape}, {scales.shape}")
    if packed.dtype != np.uint8 or scales.dtype != np.uint8:
        raise TypeError("native MXFP4 indices and E8M0 scales must remain uint8")
    return packed, scales


def native_payload(packed: np.ndarray, scales: np.ndarray) -> bytes:
    return packed.tobytes(order="C") + scales.tobytes(order="C")


def unpack_indices(data: bytes, count: int, bits: int) -> np.ndarray:
    """Inverse of bitpack_indices; handles byte-crossing fixed-width codes."""
    result = np.empty(count, dtype=np.uint32)
    mask = (1 << bits) - 1
    for i in range(count):
        bitpos = i * bits
        byte = bitpos >> 3
        shift = bitpos & 7
        word = int.from_bytes(data[byte:byte + 3], "little")
        result[i] = (word >> shift) & mask
    return result


def relative_value_error(original_codes: np.ndarray, reconstructed_codes: np.ndarray,
                         scales: np.ndarray) -> float:
    original = FP4[original_codes.astype(np.int64)]
    reconstructed = FP4[reconstructed_codes.astype(np.int64)]
    scale = np.exp2(scales.astype(np.float64) - 127.0)
    scale = np.repeat(scale, 32, axis=1)
    numerator = np.linalg.norm((original.astype(np.float64) - reconstructed.astype(np.float64)) * scale)
    denominator = max(float(np.linalg.norm(original.astype(np.float64) * scale)), 1e-30)
    return float(numerator / denominator)


def kmeans(samples: torch.Tensor, k: int, seed: int) -> torch.Tensor:
    """Deterministic Lloyd k-means over native FP4 group vectors."""
    generator = torch.Generator(device="cpu").manual_seed(seed + k)
    n = samples.shape[0]
    train_n = min(n, 4096)
    if train_n < n:
        train = samples[torch.randperm(n, generator=generator)[:train_n]].contiguous()
    else:
        train = samples
    centroids = train[torch.randperm(train_n, generator=generator)[:k]].clone()
    for _ in range(18):
        x2 = (train * train).sum(dim=1, keepdim=True)
        c2 = (centroids * centroids).sum(dim=1).unsqueeze(0)
        distances = (x2 + c2 - 2.0 * (train @ centroids.T)).clamp_min_(0)
        labels = distances.argmin(dim=1)
        sums = torch.zeros_like(centroids)
        sums.index_add_(0, labels, train)
        counts = torch.bincount(labels, minlength=k).to(torch.float32).unsqueeze(1)
        updated = sums / counts.clamp_min_(1)
        empty = counts.squeeze(1) == 0
        if empty.any():
            updated[empty] = train[torch.randperm(train_n, generator=generator)[:int(empty.sum())]]
        if torch.max(torch.abs(updated - centroids)).item() < 1e-5:
            centroids = updated
            break
        centroids = updated
    return centroids


def nearest_labels(samples: torch.Tensor, codebook: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    labels = []
    c2 = (codebook * codebook).sum(dim=1).unsqueeze(0)
    for start in range(0, samples.shape[0], chunk):
        x = samples[start:start + chunk]
        x2 = (x * x).sum(dim=1, keepdim=True)
        d = (x2 + c2 - 2.0 * (x @ codebook.T)).clamp_min_(0)
        labels.append(d.argmin(dim=1))
    return torch.cat(labels)


def bitpack_indices(indices: np.ndarray, bits: int) -> bytes:
    values = np.asarray(indices, dtype=np.uint32).reshape(-1)
    out = bytearray((values.size * bits + 7) // 8)
    bitpos = 0
    for value in values:
        v = int(value)
        byte = bitpos >> 3
        shift = bitpos & 7
        word = v << shift
        out[byte] |= word & 0xFF
        if shift + bits > 8:
            out[byte + 1] |= (word >> 8) & 0xFF
        if shift + bits > 16:
            out[byte + 2] |= (word >> 16) & 0xFF
        bitpos += bits
    return bytes(out)


def run_shared_vq(packed_all: np.ndarray, scales_all: np.ndarray,
                  native_per_expert: list[bytes]) -> dict:
    # Shape [expert,row,group32,element32], preserving native 32-value scale groups.
    codes = unpack_nibbles(packed_all).reshape(len(EXPERTS), TILE, TILE // 32, 32)
    values = torch.from_numpy(FP4[codes.astype(np.int64)].reshape(-1, 32).copy())
    rows = []
    best = None
    for k in CODEBOOK_SIZES:
        centroids = kmeans(values, k, SEED)
        # Codebook entries are native FP4 symbols, not floating-point weights.
        quantized = FP4[np.abs(centroids.unsqueeze(-1) - torch.from_numpy(FP4)).argmin(dim=-1).numpy()]
        proto_codes = np.abs(quantized[:, :, None] - FP4[None, None, :]).argmin(axis=-1).astype(np.uint8)
        proto_codes = np.unique(proto_codes, axis=0)
        proto_values = torch.from_numpy(FP4[proto_codes.astype(np.int64)].copy())
        labels = nearest_labels(values, proto_values).numpy().astype(np.uint32)
        reconstructed = proto_codes[labels].reshape(codes.shape)
        per_expert_errors = [
            relative_value_error(codes[i].reshape(TILE, TILE), reconstructed[i].reshape(TILE, TILE), scales_all[i])
            for i in range(len(EXPERTS))
        ]
        bits = max(1, math.ceil(math.log2(len(proto_codes))))
        index_blob = bitpack_indices(labels, bits)
        proto_blob = pack_nibbles(proto_codes)
        scale_blob = scales_all.tobytes(order="C")
        header = struct.pack("<4sIIIIIIII", b"MVQ1", len(EXPERTS), TILE, TILE,
                             len(proto_codes), bits, len(labels), LAYER, 1)
        expert_ids_blob = np.asarray(EXPERTS, dtype="<u2").tobytes()
        payload = header + expert_ids_blob + struct.pack("<I", len(proto_blob)) + proto_blob
        payload += struct.pack("<I", len(index_blob)) + index_blob
        payload += struct.pack("<I", len(scale_blob)) + scale_blob
        # Decode the actual serialized sections, not merely the pre-serialization
        # arrays, and verify native symbol and scale reconstruction.
        decoded_proto = unpack_nibbles(
            np.frombuffer(proto_blob, dtype=np.uint8).reshape(len(proto_codes), 16)
        )
        decoded_labels = unpack_indices(index_blob, len(labels), bits)
        decoded_scales = np.frombuffer(scale_blob, dtype=np.uint8).reshape(scales_all.shape)
        decoded_codes = decoded_proto[decoded_labels].reshape(codes.shape)
        decoder_exact = bool(
            np.array_equal(decoded_codes, reconstructed)
            and np.array_equal(decoded_scales, scales_all)
        )
        if not decoder_exact:
            raise AssertionError("VQ serialized decoder failed native symbol/scale round trip")
        zlib_size = len(zlib.compress(payload, 9))
        zstd_size = len(ZC.compress(payload))
        row = {
            "requested_codebook_size": k,
            "actual_codebook_size": int(len(proto_codes)),
            "index_bits": bits,
            "vectors": int(len(labels)),
            "codebook_bytes": len(proto_blob),
            "index_bytes": len(index_blob),
            "scale_bytes": len(scale_blob),
            "serialized_bytes": len(payload),
            "zlib_bytes": zlib_size,
            "zstd_bytes": zstd_size,
            "relative_value_error_mean": float(np.mean(per_expert_errors)),
            "relative_value_error_max": float(np.max(per_expert_errors)),
            "relative_value_error_per_expert": per_expert_errors,
            "ratio_vs_sum_native_zlib": sum(len(zlib.compress(x, 9)) for x in native_per_expert) / zlib_size,
            "ratio_vs_sum_native_zstd": sum(len(ZC.compress(x)) for x in native_per_expert) / zstd_size,
            "vq_decoder_exact_match": decoder_exact,
            "native_symbol_exact_match": bool(np.array_equal(reconstructed, codes)),
        }
        rows.append(row)
        if best is None or zstd_size < best["zstd_bytes"]:
            best = row
    return {"sweeps": rows, "best_by_zstd": best}


def run_base_delta(packed_all: np.ndarray, scales_all: np.ndarray,
                   native_per_expert: list[bytes]) -> dict:
    codes = unpack_nibbles(packed_all)
    base_codes = codes[0]
    base_scales = scales_all[0]
    deltas_codes = ((codes[1:].astype(np.int16) - base_codes.astype(np.int16)) & 0x0F).astype(np.uint8)
    deltas_scales = ((scales_all[1:].astype(np.int16) - base_scales.astype(np.int16)) & 0xFF).astype(np.uint8)
    rebuilt_codes = ((base_codes[None].astype(np.uint16) + deltas_codes.astype(np.uint16)) & 0x0F).astype(np.uint8)
    rebuilt_scales = ((base_scales[None].astype(np.uint16) + deltas_scales.astype(np.uint16)) & 0xFF).astype(np.uint8)
    exact = bool(np.array_equal(rebuilt_codes, codes[1:]) and np.array_equal(rebuilt_scales, scales_all[1:]))
    if not exact:
        raise AssertionError("base-delta decoder failed exact native-symbol round trip")
    base_blob = native_payload(packed_all[0], base_scales)
    delta_code_blob = pack_nibbles(deltas_codes)
    delta_scale_blob = deltas_scales.tobytes(order="C")
    header = struct.pack("<4sIIIIII", b"MBD1", len(EXPERTS), TILE, TILE,
                         len(delta_code_blob), LAYER, 1)
    expert_ids_blob = np.asarray(EXPERTS, dtype="<u2").tobytes()
    payload = header + expert_ids_blob + struct.pack("<I", len(base_blob)) + base_blob
    payload += struct.pack("<I", len(delta_code_blob)) + delta_code_blob
    payload += struct.pack("<I", len(delta_scale_blob)) + delta_scale_blob
    # Round-trip from the actual serialized base and delta sections.
    packed_nbytes = TILE * (TILE // 2)
    base_codes_decoded = unpack_nibbles(
        np.frombuffer(base_blob[:packed_nbytes], dtype=np.uint8).reshape(TILE, TILE // 2)
    )
    base_scales_decoded = np.frombuffer(
        base_blob[packed_nbytes:], dtype=np.uint8
    ).reshape(TILE, TILE // 32)
    delta_codes_decoded = unpack_nibbles(
        np.frombuffer(delta_code_blob, dtype=np.uint8).reshape(len(EXPERTS) - 1, TILE, TILE // 2)
    )
    delta_scales_decoded = np.frombuffer(
        delta_scale_blob, dtype=np.uint8
    ).reshape(len(EXPERTS) - 1, TILE, TILE // 32)
    all_codes_decoded = np.concatenate((
        base_codes_decoded[None],
        ((base_codes_decoded[None].astype(np.uint16) + delta_codes_decoded.astype(np.uint16)) & 0x0F).astype(np.uint8),
    ), axis=0)
    all_scales_decoded = np.concatenate((
        base_scales_decoded[None],
        ((base_scales_decoded[None].astype(np.uint16) + delta_scales_decoded.astype(np.uint16)) & 0xFF).astype(np.uint8),
    ), axis=0)
    serialized_exact = bool(
        np.array_equal(all_codes_decoded, codes)
        and np.array_equal(all_scales_decoded, scales_all)
    )
    if not serialized_exact:
        raise AssertionError("base-delta serialized decoder failed exact native round trip")
    zlib_size = len(zlib.compress(payload, 9))
    zstd_size = len(ZC.compress(payload))
    native_zlib = sum(len(zlib.compress(x, 9)) for x in native_per_expert)
    native_zstd = sum(len(ZC.compress(x)) for x in native_per_expert)
    return {
        "base_expert_id": EXPERTS[0],
        "delta_experts": list(EXPERTS[1:]),
        "base_bytes": len(base_blob),
        "packed_code_delta_bytes": len(delta_code_blob),
        "scale_delta_bytes": len(delta_scale_blob),
        "serialized_bytes": len(payload),
        "zlib_bytes": zlib_size,
        "zstd_bytes": zstd_size,
        "native_sum_zlib_bytes": native_zlib,
        "native_sum_zstd_bytes": native_zstd,
        "ratio_vs_sum_native_zlib": native_zlib / zlib_size,
        "ratio_vs_sum_native_zstd": native_zstd / zstd_size,
        "decoder_exact_match": serialized_exact,
        "mean_changed_code_fraction": float(np.mean(deltas_codes != 0)),
        "mean_changed_scale_fraction": float(np.mean(deltas_scales != 0)),
        "code_delta_entropy_bits_per_symbol": float(entropy(deltas_codes.reshape(-1))),
        "scale_delta_entropy_bits_per_symbol": float(entropy(deltas_scales.reshape(-1))),
    }


def entropy(values: np.ndarray) -> float:
    counts = np.bincount(values.astype(np.int64).reshape(-1), minlength=256).astype(np.float64)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def main() -> None:
    torch.set_num_threads(1)
    packed_list, scale_list = [], []
    native = []
    for expert in EXPERTS:
        packed, scales = read_native_expert(expert)
        packed_list.append(packed)
        scale_list.append(scales)
        native.append(native_payload(packed, scales))
        print(json.dumps({"loaded_expert": expert, "packed_bytes": packed.nbytes,
                          "scale_bytes": scales.nbytes}), flush=True)
    packed_all = np.stack(packed_list)
    scales_all = np.stack(scale_list)
    native_zlib = [len(zlib.compress(blob, 9)) for blob in native]
    native_zstd = [len(ZC.compress(blob)) for blob in native]
    result = {
        "dataset": REPO,
        "layer": LAYER,
        "projection": PROJECTION,
        "experts": list(EXPERTS),
        "tile": [TILE, TILE],
        "source_format": "native MXFP4 E2M1 packed nibbles + E8M0 group-32 scale bytes",
        "decoded_fp16_used_for_storage_or_fitting": False,
        "native_tile_bytes_per_expert": len(native[0]),
        "native_zlib_bytes_per_expert": native_zlib,
        "native_zstd_bytes_per_expert": native_zstd,
        "native_sum_zlib_bytes": sum(native_zlib),
        "native_sum_zstd_bytes": sum(native_zstd),
        "native_concat_zlib_bytes": len(zlib.compress(b"".join(native), 9)),
        "native_concat_zstd_bytes": len(ZC.compress(b"".join(native))),
        "shared_subvector_codebooks": run_shared_vq(packed_all, scales_all, native),
        "base_subtraction_entropy": run_base_delta(packed_all, scales_all, native),
    }
    Path("kimi_native_cross_expert_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
