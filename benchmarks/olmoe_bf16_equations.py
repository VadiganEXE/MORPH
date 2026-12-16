"""BF16 MoE expert benchmark: global separable equations + packed residuals.

Uses one unquantized expert matrix from OLMoE-1B-7B-0125. The shared equation
is W ~= A @ B; its factors are stored once for the entire matrix. The residual
is quantized groupwise and bit-packed. Every byte is counted, including factors,
scales, headers, and packed residual codes. The decoded payload is what is scored.
"""
from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

REPO = "allenai/OLMoE-1B-7B-0125"
SHARD = "model-00001-of-00006.safetensors"
KEY = "model.layers.0.mlp.experts.0.gate_proj.weight"
RANKS = (0, 4, 8, 16, 32, 48, 64, 96, 128)
BITS = (4, 5, 6, 8)
GROUP = 32
ERROR_LIMIT = 0.03
SEED = 20261216


def raw_bytes(t: torch.Tensor) -> bytes:
    return t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def pack_unsigned(values: torch.Tensor, bits: int) -> bytes:
    flat = values.reshape(-1).to(torch.int64)
    positions = torch.arange(flat.numel(), dtype=torch.int64) * bits
    byte_index = torch.div(positions, 8, rounding_mode="floor")
    shift = positions.remainder(8)
    packed = torch.zeros((flat.numel() * bits + 7) // 8, dtype=torch.int64)
    packed.scatter_add_(0, byte_index, (flat << shift) & 255)
    crossing = shift + bits > 8
    if bool(crossing.any()):
        packed.scatter_add_(
            0, byte_index[crossing] + 1,
            flat[crossing] >> (8 - shift[crossing]),
        )
    return bytes(packed.to(torch.uint8).tolist())


def unpack_unsigned(payload: bytes, count: int, bits: int) -> torch.Tensor:
    packed = torch.tensor(list(payload), dtype=torch.int64)
    positions = torch.arange(count, dtype=torch.int64) * bits
    byte_index = torch.div(positions, 8, rounding_mode="floor")
    shift = positions.remainder(8)
    values = (packed[byte_index] >> shift) & ((1 << bits) - 1)
    crossing = shift + bits > 8
    if bool(crossing.any()):
        high = packed[byte_index[crossing] + 1] << (8 - shift[crossing])
        values[crossing] |= high & ((1 << bits) - 1)
    return values


def self_test_bitpacking() -> None:
    generator = torch.Generator().manual_seed(SEED)
    for bits in BITS:
        count = 4096
        values = torch.randint(0, 1 << bits, (count,), generator=generator, dtype=torch.int64)
        encoded = pack_unsigned(values, bits)
        decoded = unpack_unsigned(encoded, count, bits)
        if not torch.equal(values, decoded):
            raise AssertionError(f"{bits}-bit pack/unpack round-trip failed")


def quantize_residual(residual: torch.Tensor, bits: int):
    if residual.numel() % GROUP:
        raise ValueError("matrix element count must be divisible by group size")
    qmax = (1 << (bits - 1)) - 1
    groups = residual.float().reshape(-1, GROUP)
    scale = groups.abs().amax(dim=1).clamp_min(1e-12) / qmax
    q = torch.round(groups / scale[:, None]).clamp(-qmax, qmax).to(torch.int16)
    decoded_codes = q.to(torch.int32) + qmax
    code_payload = pack_unsigned(decoded_codes, bits)
    scale_payload = raw_bytes(scale.to(torch.float16))
    decoded_u = unpack_unsigned(code_payload, residual.numel(), bits).reshape_as(groups)
    decoded_q = decoded_u.to(torch.float32) - qmax
    decoded_scale = torch.frombuffer(bytearray(scale_payload), dtype=torch.float16).float()
    reconstructed = (decoded_q * decoded_scale[:, None]).reshape_as(residual)
    if not torch.equal(decoded_u, decoded_codes.to(torch.int64)):
        raise AssertionError(f"{bits}-bit residual pack/unpack mismatch")
    return reconstructed.to(residual.dtype), code_payload, scale_payload


def rel_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).norm() /
                 expected.float().norm().clamp_min(1e-12))


def main() -> None:
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    self_test_bitpacking()
    print(json.dumps({"stage": "bitpacking_self_test", "pass": True}), flush=True)
    path = hf_hub_download(repo_id=REPO, filename=SHARD, repo_type="model")
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if KEY not in keys:
            raise KeyError(f"{KEY} missing from {SHARD}")
        checkpoint_weight = f.get_tensor(KEY).contiguous()
    checkpoint_dtype = str(checkpoint_weight.dtype)
    if checkpoint_weight.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(f"unsupported source dtype: {checkpoint_weight.dtype}")
    # Benchmark FP16 deployment storage even when the public checkpoint is FP32.
    # The FP16-cast tensor is the exact reference being compressed.
    weight = checkpoint_weight.to(torch.float16).contiguous()
    rows, cols = weight.shape
    if weight.numel() % GROUP:
        raise ValueError(f"shape {tuple(weight.shape)} is not divisible by group {GROUP}")
    w = weight.float()
    source_raw = raw_bytes(weight)
    source_z = zlib.compress(source_raw, level=9)
    generator = torch.Generator().manual_seed(SEED + 1)
    x = torch.randn((256, cols), generator=generator, dtype=torch.float32)
    reference_output = F.linear(x, w)
    # Exact SVD gives a deterministic shared separable basis for all matrix entries.
    u, singular, vh = torch.linalg.svd(w, full_matrices=False)
    trials = []
    best = None
    for rank in RANKS:
        if rank == 0:
            a = torch.empty((rows, 0), dtype=torch.float16)
            b = torch.empty((0, cols), dtype=torch.float16)
            base = torch.zeros_like(w)
            factor_payload = b""
        else:
            a = (u[:, :rank] * singular[:rank]).to(torch.float16).contiguous()
            b = vh[:rank, :].to(torch.float16).contiguous()
            base = a.float() @ b.float()
            factor_payload = (
                b"MORPHSEPBF16" + struct.pack("<III", rows, cols, rank)
                + raw_bytes(a) + raw_bytes(b)
            )
        residual = w - base
        for bits in BITS:
            residual_hat, code_payload, scale_payload = quantize_residual(residual, bits)
            reconstructed = base + residual_hat.float()
            weight_error = rel_error(reconstructed, w)
            output_error = rel_error(F.linear(x, reconstructed), reference_output)
            payload = (
                b"MORPHBF16EQ1"
                + struct.pack("<IIII", rows, cols, rank, bits)
                + struct.pack("<II", len(factor_payload), len(code_payload))
                + struct.pack("<I", len(scale_payload))
                + factor_payload + code_payload + scale_payload
            )
            packed_z = zlib.compress(payload, level=9)
            # Compare the actual packed file and its zlib form against both
            # native 16-bit bytes and a losslessly compressed native baseline.
            result = {
                "rank": rank,
                "residual_bits": bits,
                "weight_error": weight_error,
                "activation_error": output_error,
                "equation_explained_energy": max(0.0, 1.0 - float(residual.square().sum() / w.square().sum())),
                "factor_bytes": len(factor_payload),
                "residual_code_bytes": len(code_payload),
                "residual_scale_bytes": len(scale_payload),
                "payload_bytes": len(payload),
                "payload_zlib_bytes": len(packed_z),
                "ratio_vs_native_16bit": len(source_raw) / len(payload),
                "ratio_vs_native_zlib": len(source_z) / len(packed_z),
                "pass": (
                    rank > 0
                    and weight_error <= ERROR_LIMIT
                    and output_error <= ERROR_LIMIT
                    and len(packed_z) < len(source_z)
                ),
            }
            trials.append(result)
            print(json.dumps({"stage": "trial", **result}), flush=True)
            if result["pass"] and (best is None or len(packed_z) < best["payload_zlib_bytes"]):
                best = result
    summary = {
        "dataset": REPO,
        "checkpoint_precision": checkpoint_dtype,
        "compression_reference_precision": str(weight.dtype),
        "tensor": KEY,
        "shape": [rows, cols],
        "values": weight.numel(),
        "error_limit": ERROR_LIMIT,
        "group_size": GROUP,
        "native_16bit_bytes": len(source_raw),
        "native_zlib_bytes": len(source_z),
        "ranks": list(RANKS),
        "residual_bits": list(BITS),
        "trials": trials,
        "best_passing": best,
        "pass": best is not None,
        "note": "FP16 reference is explicitly cast from the checkpoint tensor. This is a shared low-rank equation plus quantized residual baseline; it is not yet the requested sparse-residual symbolic-regression format.",
    }
    Path("olmoe_bf16_equation_results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"stage": "complete", **summary}), flush=True)
    if best is None:
        raise SystemExit("No representation beat native 16-bit storage under the 3% error limits.")


if __name__ == "__main__":
    main()
