"""Benchmark packed tolerance-window SVD+equation overrides on a Kimi tile."""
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
    svd_only = fit_masked_svd_equation(
        weight,
        rank=8,
        max_relative_error=0.01,
        max_equations=0,
        seed=20261216,
    )
    report = fit_masked_svd_equation(
        weight,
        rank=8,
        max_relative_error=0.01,
        max_equations=4,
        population_size=128,
        generations=4,
        optimization_steps=50,
        min_validation_r2=0.02,
        seed=20261216,
    )
    decoded_payload = report.decode()
    svd_only_decoded = svd_only.decode()
    generator = torch.Generator(device="cpu").manual_seed(20261216)
    probe = torch.randn((256, TILE), generator=generator, dtype=torch.float32)
    reference_output = weight.float() @ probe.T
    reconstructed_output = decoded_payload.float() @ probe.T
    svd_only_output = svd_only_decoded.float() @ probe.T
    svd_only_activation_relative_error = float(
        torch.linalg.vector_norm(svd_only_output - reference_output)
        / torch.linalg.vector_norm(reference_output).clamp_min(1e-30)
    )
    activation_relative_error = float(
        torch.linalg.vector_norm(reconstructed_output - reference_output)
        / torch.linalg.vector_norm(reference_output).clamp_min(1e-30)
    )
    if not torch.equal(decoded_payload, report.reconstruction):
        raise AssertionError("serialized decoder differs from encoder reconstruction")
    result = {
        "dataset": REPO,
        "source": "MXFP4 E2M1 + E8M0 group-32 scales decoded to FP16",
        "layer": LAYER,
        "expert": EXPERT,
        "projection": PROJECTION,
        "tile": [TILE, TILE],
        "svd_rank": report.rank,
        "svd_only_control": {
            "equation_count": 0,
            "hit_rate": svd_only.hit_rate,
            "override_count": svd_only.override_count,
            "relative_frobenius_error": svd_only.relative_error,
            "payload_bytes": svd_only.payload_bytes,
            "compressed_payload_bytes": svd_only.compressed_payload_bytes,
            "random_activation_probe_relative_error": svd_only_activation_relative_error,
        },
        "equation_added_delta": {
            "hit_rate_points": (report.hit_rate - svd_only.hit_rate) * 100.0,
            "compressed_bytes_saved_vs_svd_only": svd_only.compressed_payload_bytes - report.compressed_payload_bytes,
        },
        "equation_count": len(report.equations),
        "equations": [e.expression for e in report.equations],
        "candidate_count": report.candidate_count,
        "epsilon": report.epsilon,
        "hit_rate": report.hit_rate,
        "override_count": report.override_count,
        "override_fraction": 1.0 - report.hit_rate,
        "relative_frobenius_error": report.relative_error,
        "random_activation_probe_relative_error": activation_relative_error,
        "random_activation_probe_count": int(probe.shape[0]),
        "equation_bytes": report.equation_bytes,
        "svd_bytes": report.svd_bytes,
        "packed_mask_bytes": report.mask_bytes,
        "absolute_override_bytes": report.override_value_bytes,
        "payload_bytes": report.payload_bytes,
        "compressed_payload_bytes": report.compressed_payload_bytes,
        "decoded_fp16_zlib_bytes": report.original_compressed_bytes,
        "native_mxfp4_zlib_bytes": native_zlib,
        "ratio_vs_decoded_fp16_zlib": report.original_compressed_bytes / max(report.compressed_payload_bytes, 1),
        "ratio_vs_native_mxfp4_zlib": native_zlib / max(report.compressed_payload_bytes, 1),
        "search_seconds": report.search_seconds,
        "decoder_exact_match": True,
        "beats_native_mxfp4": report.compressed_payload_bytes < native_zlib,
    }
    Path("kimi_masked_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
