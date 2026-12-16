"""Global separable-equation (low-rank) benchmark for a complete Kimi matrix."""
from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from kimi_real_weights import BUNDLE, REPO, decode_mxfp4
from kimi_shared_tile_equations import quantize_e2m1, decode_e2m1, relative_error

SEED = 20261216
RANKS = (0, 8, 16, 32, 64, 128, 256, 384, 512)


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    path = hf_hub_download(repo_id=REPO, filename=BUNDLE, repo_type="model")
    prefix = "language_model.model.layers.1.block_sparse_moe.experts.0.w1"
    with safe_open(path, framework="pt", device="cpu") as f:
        packed = f.get_tensor(prefix + ".weight_packed").contiguous()
        scales = f.get_tensor(prefix + ".weight_scale").contiguous()
        weight = decode_mxfp4(packed, scales).float().contiguous()

    rows, cols = weight.shape
    q = max(RANKS)
    u, singular, v = torch.pca_lowrank(weight, q=q, center=False, niter=2)
    generator = torch.Generator().manual_seed(SEED + 901)
    x = torch.randn((64, cols), generator=generator)
    reference_output = F.linear(x, weight)

    native = bytes(packed.untyped_storage()) + bytes(scales.untyped_storage())
    native_z = zlib.compress(native, level=9)
    results = []
    best = None

    for rank in RANKS:
        if rank == 0:
            factor_payload = b""
            base = torch.zeros_like(weight)
        else:
            coeff16 = (u[:, :rank] * singular[:rank]).to(torch.float16).contiguous()
            basis16 = v[:, :rank].T.to(torch.float16).contiguous()
            factor_payload = (
                b"MORPHSEP1" + struct.pack("<III", rows, cols, rank)
                + coeff16.view(torch.uint8).numpy().tobytes()
                + basis16.view(torch.uint8).numpy().tobytes()
            )
            base = coeff16.float() @ basis16.float()

        residual = weight - base
        residual_hat, residual_payload, _ = quantize_e2m1(residual)
        decoded_residual = decode_e2m1(residual_payload, (rows, cols))
        if not torch.equal(residual_hat, decoded_residual):
            raise AssertionError("E2M1 residual stream failed exact round-trip")
        reconstructed = base + decoded_residual
        weight_error = relative_error(reconstructed, weight)
        activation_error = relative_error(F.linear(x, reconstructed), reference_output)

        factor_z = zlib.compress(factor_payload, level=9) if factor_payload else b""
        residual_z = zlib.compress(residual_payload, level=9)
        total_payload = (
            b"MORPHSEP2" + struct.pack("<II", len(factor_z), len(residual_z))
            + factor_z + residual_z
        )
        result = {
            "rank": rank,
            "weight_error": weight_error,
            "activation_error": activation_error,
            "factor_raw_bytes": len(factor_payload),
            "factor_zlib_bytes": len(factor_z),
            "residual_raw_bytes": len(residual_payload),
            "residual_zlib_bytes": len(residual_z),
            "total_bytes": len(total_payload),
            "ratio_vs_native_raw": len(native) / len(total_payload),
            "ratio_vs_native_zlib": len(native_z) / len(total_payload),
            # A zero-rank model is the original matrix stored entirely as a
            # residual. It is an error-only baseline, never a compression pass.
            "pass": (
                rank > 0
                and weight_error <= 0.05
                and activation_error <= 0.05
                and len(total_payload) < len(native_z)
            ),
        }
        results.append(result)
        print(json.dumps({"stage": "rank_trial", **result}), flush=True)
        if result["pass"] and (best is None or result["total_bytes"] < best["total_bytes"]):
            best = result

    summary = {
        "dataset": REPO,
        "matrix": {"layer": 1, "projection": "w1", "shape": [rows, cols]},
        "method": "global separable equations: W ~= sum_k a_k(row) * b_k(column) + E2M1 residual",
        "native_mxfp4_raw_bytes": len(native),
        "native_mxfp4_zlib_bytes": len(native_z),
        "ranks_tested": list(RANKS),
        "trials": results,
        "best_passing": best,
        "pass": best is not None and best["rank"] > 0,
    }
    Path("kimi_global_separable_equations.json").write_text(json.dumps(summary, indent=2))
    Path("kimi_global_separable_equations.md").write_text(
        "# MORPH global separable equation benchmark\n\n"
        + "\n".join(
            f"- **rank {r['rank']}:** error={r['weight_error']:.4%}, "
            f"activation={r['activation_error']:.4%}, total={r['total_bytes']:,} bytes, "
            f"vs compressed native={r['ratio_vs_native_zlib']:.4f}x"
            for r in results
        )
        + "\n"
    )
    print(json.dumps({"stage": "complete", **summary}), flush=True)


if __name__ == "__main__":
    main()
