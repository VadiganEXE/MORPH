"""Benchmark SVD + equations + sparse corrections on a real Kimi MXFP4 tile (v2)."""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from kimi_real_weights import BUNDLE, REPO, decode_mxfp4
from morph.hybrid import fit_svd_equation_sparse


LAYER = 1
PROJECTION = "w1"
TILE = 128


def main() -> None:
    torch.set_num_threads(1)
    path = hf_hub_download(repo_id=REPO, filename=BUNDLE, repo_type="model")
    prefix = (
        f"language_model.model.layers.{LAYER}.block_sparse_moe."
        f"experts.0.{PROJECTION}"
    )
    with safe_open(path, framework="pt", device="cpu") as handle:
        packed = handle.get_tensor(prefix + ".weight_packed")
        scales = handle.get_tensor(prefix + ".weight_scale")
        weight = decode_mxfp4(packed, scales)
        tile = weight[:TILE, :TILE].contiguous()
        packed_tile = packed[:TILE, : TILE // 2].contiguous()
        scale_tile = scales[:TILE, : TILE // 32].contiguous()

    native_payload = (
        bytes(packed_tile.untyped_storage()) + bytes(scale_tile.untyped_storage())
    )
    native_zlib = len(zlib.compress(native_payload, level=9))
    report = fit_svd_equation_sparse(
        tile,
        rank=8,
        max_relative_error=0.05,
        max_equations=4,
        population_size=32,
        generations=3,
        optimization_steps=80,
        min_validation_r2=0.02,
        seed=20261216,
    )
    result = {
        "dataset": REPO,
        "bundle": BUNDLE,
        "source_format": "MXFP4 E2M1 + E8M0 group-32 scales",
        "layer": LAYER,
        "expert": 0,
        "projection": PROJECTION,
        "tile_shape": list(tile.shape),
        "tile_coordinates": "rows 0:128, columns 0:128",
        "svd_rank": report.rank,
        "equation_count": len(report.equations),
        "equations": [equation.expression for equation in report.equations],
        "candidate_count": report.candidate_count,
        "sparse_corrections": report.correction_indices.numel(),
        "equation_bytes": report.equation_bytes,
        "svd_bytes": report.svd_bytes,
        "sparse_bytes": report.sparse_bytes,
        "compressed_payload_bytes": report.compressed_payload_bytes,
        "decoded_fp16_zlib_bytes": report.original_compressed_bytes,
        "native_mxfp4_zlib_bytes": native_zlib,
        "ratio_vs_decoded_fp16_zlib": report.compression_ratio,
        "ratio_vs_native_mxfp4_zlib": native_zlib / max(report.compressed_payload_bytes, 1),
        "relative_weight_error": report.relative_error,
        "requested_relative_error": 0.05,
        "equation_search_seconds": report.equation_search_seconds,
        "decoder_matches_encoder": torch.equal(report.decode(), report.reconstruction),
    }
    Path("kimi_hybrid_tile_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
