"""Full-matrix tiled validation of polynomial equations + MXFP4 residuals.

Unlike the exploratory 4x4 sample, this benchmark visits every 64x64 tile in
all ten selected real Kimi expert matrices. It compares a zero-base residual
against degree-1/2/3/4/5 coordinate polynomial bases. Every candidate residual
is encoded as E2M1 nibbles with E8M0 scales and entropy-coded only when smaller.
A tile is accepted only when both weight and activation-output relative errors
are <= 5%.
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from kimi_real_weights import BUNDLE, LAYERS_AND_PROJECTIONS, REPO, decode_mxfp4
from kimi_tile_mixed_search import (
    ERROR_LIMIT,
    TILE,
    output_relative_error,
    poly_features,
    fit_svd_polynomial_factors,
    fit_piecewise_polynomial,
    fit_additive,
    fit_dct_sparse,
    quantize_e2m1_residual,
    quantize_residual,
)


DEGREES = (1, 2, 3, 4, 5)
RESULT_SUFFIX = os.environ.get("MORPH_FULL_RESULT_SUFFIX", "")
BATCH = 32
SEED = 20261215


def prepare_polynomial_bases() -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    prepared = {}
    for degree in DEGREES:
        features = poly_features(TILE, degree)
        pseudoinverse = torch.linalg.pinv(features)
        prepared[degree] = (features, pseudoinverse)
    return prepared


def polynomial_approximation(
    tile: torch.Tensor, degree: int, prepared: dict[int, tuple[torch.Tensor, torch.Tensor]]
) -> tuple[torch.Tensor, int]:
    features, pseudoinverse = prepared[degree]
    coefficients = (pseudoinverse @ tile.reshape(-1, 1)).to(torch.float16)
    approximation = (features @ coefficients.float()).reshape_as(tile)
    return approximation, coefficients.numel() * 2


def estimate_base_macs(method: str, n: int) -> int:
    if method == "zero_base":
        return 0
    if method == "row_column_additive":
        return 4 * n
    if method.startswith("coordinate_polynomial_degree_"):
        degree = int(method.rsplit("_", 1)[1])
        terms = (degree + 1) * (degree + 2) // 2
        return 2 * terms * n
    if method.startswith("piecewise_polynomial_grid_"):
        parts = method.split("_")
        grid = int(parts[3])
        degree = int(parts[-1])
        terms = (degree + 1) * (degree + 2) // 2
        return 2 * grid * terms * n
    if method.startswith("dct_sparse_"):
        fraction = float(method.rsplit("_", 1)[1])
        return 2 * n * math.ceil(n * n * fraction)
    if method.startswith("svd"):
        parts = method.split("_")
        rank = int(parts[0][3:])
        degree = int(parts[-1])
        return 2 * rank * n * (degree + 3)
    if method.startswith("polynomial_degree_1_then_dct_"):
        fraction = float(method.rsplit("_", 1)[1])
        polynomial_macs = 2 * 3 * n
        dct_macs = 2 * n * math.ceil(n * n * fraction)
        return polynomial_macs + dct_macs
    return 0


def residual_sequence_candidates(
    tile: torch.Tensor,
    prepared: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> list[tuple[str, torch.Tensor, int]]:
    first, first_bytes = polynomial_approximation(tile, 1, prepared)
    residual = tile - first
    proposals = []
    for fraction in (0.01, 0.02, 0.05, 0.10):
        second, second_bytes = fit_dct_sparse(residual, fraction)
        proposals.append((
            f"polynomial_degree_1_then_dct_{fraction:.2f}",
            first + second,
            first_bytes + second_bytes,
        ))
    return proposals


def evaluate_tile(
    tile: torch.Tensor,
    x: torch.Tensor,
    prepared: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> dict:
    norm = float(tile.norm().clamp_min(1e-12))
    candidates = [("zero_base", torch.zeros_like(tile), 0)]
    candidates.extend(residual_sequence_candidates(tile, prepared))
    for degree in DEGREES:
        base, base_bytes = polynomial_approximation(tile, degree, prepared)
        candidates.append((f"coordinate_polynomial_degree_{degree}", base, base_bytes))

    additive_base, additive_bytes = fit_additive(tile)
    candidates.append(("row_column_additive", additive_base, additive_bytes))

    for grid, degree in ((2, 1), (2, 2)):
        base, base_bytes = fit_piecewise_polynomial(tile, grid, degree)
        candidates.append((f"piecewise_polynomial_grid_{grid}_degree_{degree}", base, base_bytes))

    for fraction in (0.01, 0.02, 0.05, 0.10):
        base, base_bytes = fit_dct_sparse(tile, fraction)
        candidates.append((f"dct_sparse_{fraction:.2f}", base, base_bytes))

    svd_factors = torch.linalg.svd(tile, full_matrices=False)
    for rank, degree in ((2, 2), (2, 3), (2, 4), (4, 2)):
        base, base_bytes = fit_svd_polynomial_factors(
            tile, rank, degree, svd_factors
        )
        candidates.append((
            f"svd{rank}_polynomial_factors_degree_{degree}",
            base,
            base_bytes,
        ))

    evaluated = []
    for name, base, base_bytes in candidates:
        residual = tile - base
        quantized_options = [
            ("e2m1", *quantize_e2m1_residual(residual)),
            ("signed_1bit_e8m0", *quantize_residual(residual, 1, "e8m0")),
            ("signed_2bit_e8m0", *quantize_residual(residual, 2, "e8m0")),
            ("signed_3bit_e8m0", *quantize_residual(residual, 3, "e8m0")),
        ]
        for quantizer_name, residual_hat, residual_bytes, layout in quantized_options:
            reconstructed = base + residual_hat
            weight_error = float((reconstructed - tile).norm()) / norm
            output_error = output_relative_error(x, tile, reconstructed)
            encoded_bytes = 24 + base_bytes + residual_bytes
            native_bytes = tile.numel() // 2 + tile.numel() // 32
            evaluated.append({
                "method": name,
                "residual_quantizer": quantizer_name,
                "base_bytes": base_bytes,
                "residual_bytes": residual_bytes,
                "encoded_bytes": encoded_bytes,
                "native_mxfp4_bytes": native_bytes,
                "ratio_vs_native_mxfp4": native_bytes / encoded_bytes,
                "relative_weight_error": weight_error,
                "relative_activation_output_error": output_error,
                "estimated_base_macs": estimate_base_macs(name, tile.shape[0]),
                "estimated_total_macs_including_dense_residual": tile.numel() + estimate_base_macs(name, tile.shape[0]),
                "estimated_compute_ratio_vs_dense": (
                    tile.numel() + estimate_base_macs(name, tile.shape[0])
                ) / tile.numel(),
                "meets_95pct_accuracy": weight_error <= ERROR_LIMIT and output_error <= ERROR_LIMIT,
                "residual_layout": layout,
            })
    native_bytes = tile.numel() // 2 + tile.numel() // 32
    evaluated.append({
        "method": "native_mxfp4_passthrough",
        "residual_quantizer": "native_mxfp4",
        "base_bytes": 0,
        "residual_bytes": native_bytes,
        "encoded_bytes": native_bytes,
        "native_mxfp4_bytes": native_bytes,
        "ratio_vs_native_mxfp4": 1.0,
        "relative_weight_error": 0.0,
        "relative_activation_output_error": 0.0,
        "estimated_base_macs": 0,
        "estimated_total_macs_including_dense_residual": tile.numel(),
        "estimated_compute_ratio_vs_dense": 1.0,
        "meets_95pct_accuracy": True,
        "residual_layout": {"format": "native_mxfp4_passthrough"},
    })
    valid = [item for item in evaluated if item["meets_95pct_accuracy"]]
    if not valid:
        return min(
            evaluated,
            key=lambda item: (
                max(item["relative_weight_error"], item["relative_activation_output_error"]),
                item["encoded_bytes"],
            ),
        )
    return min(valid, key=lambda item: (item["encoded_bytes"], item["relative_activation_output_error"]))


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    prepared = prepare_polynomial_bases()
    path = hf_hub_download(repo_id=REPO, filename=BUNDLE, repo_type="model")
    result = {
        "dataset": REPO,
        "bundle": BUNDLE,
        "tile_size": TILE,
        "coverage": "every tile in each full source matrix; no tile sampling",
        "equation_families": ["zero_base", "coordinate_polynomial_degree_1", "coordinate_polynomial_degree_2", "coordinate_polynomial_degree_3", "coordinate_polynomial_degree_4", "coordinate_polynomial_degree_5", "svd2_polynomial_factors_degree_2", "svd2_polynomial_factors_degree_3", "svd2_polynomial_factors_degree_4", "svd4_polynomial_factors_degree_2", "row_column_additive", "piecewise_polynomial_grid_2_degree_1", "piecewise_polynomial_grid_2_degree_2", "dct_sparse_0.01", "dct_sparse_0.02", "dct_sparse_0.05", "dct_sparse_0.10", "polynomial_degree_1_then_dct_0.01", "polynomial_degree_1_then_dct_0.02", "polynomial_degree_1_then_dct_0.05", "polynomial_degree_1_then_dct_0.10"],
        "residual_format": "Compare E2M1 4-bit codes and signed 1-bit/2-bit/3-bit codes; E8M0 group-of-32 scales; zlib level 9 only when smaller",
        "error_limit": ERROR_LIMIT,
        "activation_test": f"{BATCH} seeded Gaussian vectors per tile; synthetic activation distribution, not model-captured activations",
        "matrices": [],
    }

    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for matrix_index, (layer, projection) in enumerate(LAYERS_AND_PROJECTIONS):
            prefix = f"language_model.model.layers.{layer}.block_sparse_moe.experts.0.{projection}"
            pkey, skey = prefix + ".weight_packed", prefix + ".weight_scale"
            if pkey not in keys or skey not in keys:
                raise KeyError(f"missing Kimi tensor pair for {prefix}")
            matrix = decode_mxfp4(f.get_tensor(pkey), f.get_tensor(skey)).float().contiguous()
            rows, cols = matrix.shape
            if rows % TILE or cols % TILE:
                raise ValueError(f"matrix shape {matrix.shape} is not divisible by tile size {TILE}")
            chosen = []
            for row in range(0, rows, TILE):
                for col in range(0, cols, TILE):
                    tile = matrix[row:row + TILE, col:col + TILE].contiguous()
                    x = torch.randn(BATCH, TILE)
                    selected = evaluate_tile(tile, x, prepared)
                    selected["origin"] = [row, col]
                    chosen.append(selected)

            native_bytes = matrix.numel() // 2 + matrix.numel() // 32
            encoded_bytes = sum(item["encoded_bytes"] for item in chosen)
            valid_count = sum(item["meets_95pct_accuracy"] for item in chosen)
            method_counts = dict(Counter(item["method"] for item in chosen))
            matrix_result = {
                "layer": layer,
                "projection": projection,
                "shape": [rows, cols],
                "tiles": len(chosen),
                "tiles_meeting_95pct_accuracy": valid_count,
                "native_mxfp4_bytes": native_bytes,
                "encoded_bytes": encoded_bytes,
                "storage_ratio_vs_native_mxfp4": native_bytes / encoded_bytes,
                "mean_weight_error": sum(x["relative_weight_error"] for x in chosen) / len(chosen),
                "mean_activation_output_error": sum(x["relative_activation_output_error"] for x in chosen) / len(chosen),
                "max_weight_error": max(x["relative_weight_error"] for x in chosen),
                "max_activation_output_error": max(x["relative_activation_output_error"] for x in chosen),
                "mean_estimated_compute_ratio_vs_dense": sum(
                    x["estimated_compute_ratio_vs_dense"] for x in chosen
                ) / len(chosen),
                "selected_methods": method_counts,
                "tile_results": chosen,
            }
            result["matrices"].append(matrix_result)
            print(json.dumps({
                "matrix": f"layer={layer} projection={projection}",
                "tiles": len(chosen),
                "tiles_meeting_error": valid_count,
                "storage_ratio": matrix_result["storage_ratio_vs_native_mxfp4"],
                "mean_weight_error": matrix_result["mean_weight_error"],
                "methods": method_counts,
            }), flush=True)

    all_tiles = [tile for matrix in result["matrices"] for tile in matrix["tile_results"]]
    total_encoded = sum(matrix["encoded_bytes"] for matrix in result["matrices"])
    total_native = sum(matrix["native_mxfp4_bytes"] for matrix in result["matrices"])
    result["summary"] = {
        "matrices_tested": len(result["matrices"]),
        "tiles_tested": len(all_tiles),
        "tiles_meeting_95pct_accuracy": sum(tile["meets_95pct_accuracy"] for tile in all_tiles),
        "total_encoded_bytes": total_encoded,
        "total_native_mxfp4_bytes": total_native,
        "overall_storage_ratio_vs_native_mxfp4": total_native / total_encoded,
        "mean_weight_error": sum(tile["relative_weight_error"] for tile in all_tiles) / len(all_tiles),
        "mean_activation_output_error": sum(tile["relative_activation_output_error"] for tile in all_tiles) / len(all_tiles),
        "mean_estimated_compute_ratio_vs_dense": sum(
            tile["estimated_compute_ratio_vs_dense"] for tile in all_tiles
        ) / len(all_tiles),
        "selected_methods": dict(Counter(tile["method"] for tile in all_tiles)),
        "selected_residual_quantizers": dict(Counter(tile["residual_quantizer"] for tile in all_tiles)),
    }
    result_stem = f"kimi_full_matrix_tile_results{RESULT_SUFFIX}"
    Path(f"{result_stem}.json").write_text(json.dumps(result, indent=2))
    lines = [
        "# MORPH — full-matrix tiled polynomial + MXFP4 residual validation",
        "",
        f"All {len(all_tiles):,} {TILE}×{TILE} tiles across {len(result['matrices'])} complete Kimi expert matrices were tested.",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Tiles meeting both 5% error limits | {result['summary']['tiles_meeting_95pct_accuracy']:,}/{len(all_tiles):,} |",
        f"| Encoded bytes | {total_encoded:,} |",
        f"| Native MXFP4 bytes | {total_native:,} |",
        f"| Storage ratio vs native MXFP4 | {total_native / total_encoded:.4f}× |",
        f"| Mean relative weight error | {result['summary']['mean_weight_error']:.3%} |",
        f"| Mean activation-output error | {result['summary']['mean_activation_output_error']:.3%} |",
        f"| Estimated MAC ratio vs dense GEMM | {result['summary']['mean_estimated_compute_ratio_vs_dense']:.4f}× |",
        "",
        "| Matrix | Tiles | Meeting error | Size ratio | Mean weight error | Mean output error |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for matrix in result["matrices"]:
        lines.append(
            f"| L{matrix['layer']} {matrix['projection']} | {matrix['tiles']} | "
            f"{matrix['tiles_meeting_95pct_accuracy']} | {matrix['storage_ratio_vs_native_mxfp4']:.4f}× | "
            f"{matrix['mean_weight_error']:.3%} | {matrix['mean_activation_output_error']:.3%} |"
        )
    lines.extend(["", "## Selected equation families", "", "| Method | Tiles |", "|---|---:|"])
    for method, count in result["summary"]["selected_methods"].items():
        lines.append(f"| {method} | {count:,} |")
    lines.extend(["", "## Selected residual quantizers", "", "| Quantizer | Tiles |", "|---|---:|"])
    for quantizer, count in result["summary"]["selected_residual_quantizers"].items():
        lines.append(f"| {quantizer} | {count:,} |")
    lines.extend(["", "Per-tile results are in the JSON artifact.", ""])
    Path(f"{result_stem}.md").write_text("\n".join(lines))
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
