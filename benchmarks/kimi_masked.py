"""Compare equation-only and SVD-assisted symbolic compression on Kimi."""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from kimi_real_weights import BUNDLE, REPO, decode_mxfp4
from morph.masked import fit_masked_svd_equation

LAYER, EXPERT, PROJECTION = 1, 0, "w1"
TILE = 128
RANKS = (0, 1, 2, 4, 8)
ERROR_BUDGET = 0.01


def activation_error(reference: torch.Tensor, reconstructed: torch.Tensor, probe: torch.Tensor) -> float:
    expected = reference.float() @ probe.T
    actual = reconstructed.float() @ probe.T
    return float(
        torch.linalg.vector_norm(actual - expected)
        / torch.linalg.vector_norm(expected).clamp_min(1e-30)
    )


def main() -> None:
    torch.set_num_threads(1)
    path = hf_hub_download(repo_id=REPO, filename=BUNDLE, repo_type="model")
    key = f"language_model.model.layers.{LAYER}.block_sparse_moe.experts.{EXPERT}.{PROJECTION}"
    with safe_open(path, framework="pt", device="cpu") as handle:
        packed = handle.get_tensor(key + ".weight_packed")
        scales = handle.get_tensor(key + ".weight_scale")
        decoded = decode_mxfp4(packed, scales)
        weight = decoded[:TILE, :TILE].contiguous()
        native = (
            bytes(packed[:TILE, : TILE // 2].contiguous().untyped_storage())
            + bytes(scales[:TILE, : TILE // 32].contiguous().untyped_storage())
        )
    native_zlib = len(zlib.compress(native, 9))
    fp16_zlib = len(zlib.compress(bytes(weight.contiguous().untyped_storage()), 9))
    generator = torch.Generator(device="cpu").manual_seed(20261216)
    probe = torch.randn((256, TILE), generator=generator, dtype=torch.float32)

    results = []
    for rank in RANKS:
        control = fit_masked_svd_equation(
            weight, rank=rank, max_relative_error=ERROR_BUDGET,
            max_equations=0, seed=20261216,
        )
        report = fit_masked_svd_equation(
            weight, rank=rank, max_relative_error=ERROR_BUDGET,
            max_equations=4, population_size=64, generations=3,
            optimization_steps=40, min_validation_r2=0.02, seed=20261216,
        )
        decoded_control = control.decode()
        decoded_report = report.decode()
        if not torch.equal(decoded_control, control.reconstruction):
            raise AssertionError("SVD-only decoder differs from its encoder")
        if not torch.equal(decoded_report, report.reconstruction):
            raise AssertionError("equation decoder differs from its encoder")
        row = {
            "rank": rank,
            "preprocessing": "equation-only" if rank == 0 else "FP16 SVD + equations",
            "equation_count": len(report.equations),
            "equations": [e.expression for e in report.equations],
            "candidate_count": report.candidate_count,
            "epsilon": report.epsilon,
            "error_budget": ERROR_BUDGET,
            "svd_only": {
                "hit_rate": control.hit_rate,
                "override_count": control.override_count,
                "relative_frobenius_error": control.relative_error,
                "payload_bytes": control.payload_bytes,
                "compressed_payload_bytes": control.compressed_payload_bytes,
                "activation_probe_relative_error": activation_error(weight, decoded_control, probe),
            },
            "equation_assisted": {
                "hit_rate": report.hit_rate,
                "override_count": report.override_count,
                "relative_frobenius_error": report.relative_error,
                "payload_bytes": report.payload_bytes,
                "compressed_payload_bytes": report.compressed_payload_bytes,
                "activation_probe_relative_error": activation_error(weight, decoded_report, probe),
            },
            "equation_delta": {
                "hit_rate_points": (report.hit_rate - control.hit_rate) * 100.0,
                "compressed_bytes_saved": control.compressed_payload_bytes - report.compressed_payload_bytes,
            },
            "ratio_vs_native_mxfp4_zlib": native_zlib / max(report.compressed_payload_bytes, 1),
            "ratio_vs_decoded_fp16_zlib": fp16_zlib / max(report.compressed_payload_bytes, 1),
            "beats_native_mxfp4": report.compressed_payload_bytes < native_zlib,
            "search_seconds": report.search_seconds,
            "decoder_exact_match": True,
        }
        results.append(row)
        print(json.dumps({"rank_result": row}), flush=True)

    output = {
        "dataset": REPO,
        "bundle": BUNDLE,
        "source_precision": "original MXFP4 E2M1 + E8M0 group-32 scales, decoded to FP16 for fitting",
        "layer": LAYER,
        "expert": EXPERT,
        "projection": PROJECTION,
        "source_shape": list(decoded.shape),
        "tile": [TILE, TILE],
        "tile_coordinates": "rows 0:128, columns 0:128",
        "native_mxfp4_tile_bytes": len(native),
        "native_mxfp4_zlib_bytes": native_zlib,
        "decoded_fp16_tile_bytes": weight.numel() * weight.element_size(),
        "decoded_fp16_zlib_bytes": fp16_zlib,
        "rank_sweep": list(RANKS),
        "results": results,
    }
    Path("kimi_masked_results.json").write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
