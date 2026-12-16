"""Run the symbolic inventor on a real decoded Kimi expert tile."""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from kimi_real_weights import BUNDLE, REPO, decode_mxfp4
from morph.inventor import invent_equations


LAYER = 1
PROJECTION = "w1"
TILE_ROWS = 128
TILE_COLS = 128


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
        decoded = decode_mxfp4(packed, scales)
        tile = decoded[:TILE_ROWS, :TILE_COLS].contiguous()
        packed_tile = packed[:TILE_ROWS, : TILE_COLS // 2].contiguous()
        scale_tile = scales[:TILE_ROWS, : TILE_COLS // 32].contiguous()

    native_payload = (
        bytes(packed_tile.untyped_storage()) + bytes(scale_tile.untyped_storage())
    )
    native_zlib_bytes = len(zlib.compress(native_payload, level=9))
    report = invent_equations(
        tile,
        max_equations=4,
        population_size=128,
        generations=4,
        optimization_steps=50,
        min_validation_r2=0.02,
        max_relative_error=0.05,
        seed=20261216,
    )
    result = {
        "dataset": REPO,
        "bundle": BUNDLE,
        "source_precision": "MXFP4 E2M1 + E8M0 group-32 scales decoded to FP16",
        "layer": LAYER,
        "expert": 0,
        "projection": PROJECTION,
        "source_matrix_shape": list(decoded.shape),
        "tested_slice": [TILE_ROWS, TILE_COLS],
        "tile_coordinates": "rows 0:128, columns 0:128",
        "native_mxfp4_tile_bytes": len(native_payload),
        "native_mxfp4_tile_zlib_bytes": native_zlib_bytes,
        "equation_count": len(report.equations),
        "equations": [
            {
                "expression": equation.expression,
                "train_r2": equation.train_r2,
                "validation_r2": equation.validation_r2,
                "complexity": equation.complexity,
            }
            for equation in report.equations
        ],
        "candidate_count": report.candidate_count,
        "validation_relative_error": report.validation_error,
        "decoded_relative_error": report.relative_error,
        "equation_bytes": report.equation_bytes,
        "residual_raw_bytes": report.residual_bytes,
        "residual_zlib_bytes": report.residual_compressed_bytes,
        "decoded_fp16_original_bytes": report.original_bytes,
        "decoded_fp16_original_zlib_bytes": report.original_compressed_bytes,
        "equation_plus_residual_zlib_bytes": report.represented_compressed_bytes,
        "ratio_vs_decoded_fp16_zlib": report.storage_ratio_vs_zlib,
        "ratio_vs_native_mxfp4_zlib": (
            native_zlib_bytes / max(report.represented_compressed_bytes, 1)
        ),
        "search_seconds": report.train_seconds,
        "storage_win_vs_native_mxfp4": (
            report.represented_compressed_bytes < native_zlib_bytes
        ),
        "storage_win_vs_decoded_fp16_zlib": (
            report.represented_compressed_bytes < report.original_compressed_bytes
        ),
    }
    Path("kimi_symbolic_inventor_results.json").write_text(
        json.dumps(result, indent=2)
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
