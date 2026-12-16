"""Incremental rank-one equation sweep on real Kimi K3.1 expert tiles.

Each singular component is one separable equation:
    E_k(i,j) = (sqrt(s_k) * U[i,k]) * (sqrt(s_k) * Vh[k,j])
The residual is updated after every component. For each requested residual
budget, the benchmark retains the largest residual entries exactly and measures
the error in everything omitted.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from kimi_real_weights import BUNDLE, LAYERS_AND_PROJECTIONS, REPO, decode_mxfp4
from huggingface_hub import hf_hub_download
from safetensors import safe_open


RESIDUAL_BUDGETS = (0.95, 0.90, 0.80, 0.50, 0.30, 0.15, 0.05)
ERROR_LIMIT = 0.05
TILE = 256


def output_error(x: torch.Tensor, error_weight: torch.Tensor, reference: torch.Tensor) -> float:
    error = F.linear(x, error_weight)
    return float(error.norm() / reference.norm().clamp_min(1e-12))


def main() -> None:
    torch.set_num_threads(1)
    path = hf_hub_download(repo_id=REPO, filename=BUNDLE, repo_type="model")
    results = {
        "dataset": REPO,
        "bundle": BUNDLE,
        "tile_shape": [TILE, TILE],
        "residual_budgets": list(RESIDUAL_BUDGETS),
        "relative_weight_error_limit": ERROR_LIMIT,
        "equation": "E_k(i,j) = (sqrt(s_k)*U[i,k]) * (sqrt(s_k)*Vh[k,j])",
        "residual_policy": "retain largest-magnitude residual entries exactly as FP32 values",
        "matrices": [],
    }

    with safe_open(path, framework="pt", device="cpu") as f:
        available = set(f.keys())
        for layer, projection in LAYERS_AND_PROJECTIONS:
            prefix = (
                f"language_model.model.layers.{layer}.block_sparse_moe."
                f"experts.0.{projection}"
            )
            packed_key = prefix + ".weight_packed"
            scale_key = prefix + ".weight_scale"
            if packed_key not in available or scale_key not in available:
                raise KeyError(f"missing Kimi tensor pair: {packed_key}")
            full_weight = decode_mxfp4(
                f.get_tensor(packed_key), f.get_tensor(scale_key)
            ).contiguous()
            weight = full_weight[:TILE, :TILE].float().contiguous()
            rows, cols = weight.shape
            count = weight.numel()
            original_energy = float(weight.square().sum())
            original_norm = math.sqrt(max(original_energy, 1e-30))
            native_tile_bytes = count // 2 + count // 32
            fp16_tile_bytes = count * 2
            x = torch.randn(64, cols, dtype=torch.float32)
            reference = F.linear(x, weight)

            u, singular, vh = torch.linalg.svd(weight, full_matrices=False)
            approximation = torch.zeros_like(weight)
            found: dict[float, dict] = {}

            for component in range(min(rows, cols)):
                root = singular[component].clamp_min(0).sqrt()
                left = (u[:, component] * root).to(torch.float16).float()
                right = (vh[component, :] * root).to(torch.float16).float()
                approximation.add_(left[:, None] * right[None, :])
                residual = weight - approximation
                flat = residual.reshape(-1)
                residual_energy = float(flat.square().sum())

                for budget in RESIDUAL_BUDGETS:
                    if budget in found:
                        continue
                    retained_count = max(1, math.ceil(count * budget))
                    retained_count = min(retained_count, count)
                    top_values, top_indices = torch.topk(
                        flat.abs(), retained_count, sorted=False
                    )
                    retained_energy = float(top_values.square().sum())
                    omitted_energy = max(0.0, residual_energy - retained_energy)
                    relative_weight_error = math.sqrt(omitted_energy) / original_norm
                    if relative_weight_error > ERROR_LIMIT:
                        continue

                    error_weight = residual.clone().reshape(-1)
                    error_weight[top_indices] = 0.0
                    error_weight = error_weight.reshape(rows, cols)
                    activation_error = output_error(x, error_weight, reference)
                    if activation_error > ERROR_LIMIT:
                        continue

                    rank = component + 1
                    factor_bytes = rank * (rows + cols) * 2
                    bitmap_bytes = (count + 7) // 8
                    residual_value_bytes = retained_count * 4
                    encoded_bytes = 28 + factor_bytes + bitmap_bytes + residual_value_bytes
                    found[budget] = {
                        "equation_capture_fraction": 1.0 - budget,
                        "residual_budget_fraction": budget,
                        "rank_one_equations": rank,
                        "equation_factor_parameters": rank * (rows + cols),
                        "factor_bytes_fp16": factor_bytes,
                        "residual_values_retained": retained_count,
                        "residual_bitmap_bytes": bitmap_bytes,
                        "residual_value_bytes_fp32": residual_value_bytes,
                        "encoded_bytes": encoded_bytes,
                        "storage_ratio_vs_fp16": fp16_tile_bytes / encoded_bytes,
                        "storage_ratio_vs_native_mxfp4": native_tile_bytes / encoded_bytes,
                        "relative_weight_error_after_residual_omission": relative_weight_error,
                        "relative_activation_output_error_after_residual_omission": activation_error,
                        "unpruned_residual_l2_fraction": math.sqrt(residual_energy) / original_norm,
                    }

                if len(found) == len(RESIDUAL_BUDGETS):
                    break

            rows_out = []
            for budget in RESIDUAL_BUDGETS:
                rows_out.append(found.get(budget, {
                    "equation_capture_fraction": 1.0 - budget,
                    "residual_budget_fraction": budget,
                    "reached": False,
                }))
            matrix_result = {
                "layer": layer,
                "projection": projection,
                "source_matrix_shape": list(full_weight.shape),
                "tile_origin": [0, 0],
                "tile_shape": [rows, cols],
                "native_mxfp4_tile_bytes_estimate": native_tile_bytes,
                "fp16_tile_bytes": fp16_tile_bytes,
                "stages": rows_out,
                "all_budgets_reached": len(found) == len(RESIDUAL_BUDGETS),
            }
            results["matrices"].append(matrix_result)
            print(json.dumps({
                "completed": len(results["matrices"]),
                "matrix": f"layer={layer} projection={projection}",
                "stages_reached": [1.0 - b for b in RESIDUAL_BUDGETS if b in found],
                "stage_ranks": {
                    f"{1.0-b:.0%}_capture": found[b]["rank_one_equations"]
                    for b in RESIDUAL_BUDGETS if b in found
                },
            }), flush=True)

    Path("kimi_progressive_svd_results.json").write_text(json.dumps(results, indent=2))
    lines = [
        "# MORPH — incremental rank-one equations on real Kimi K3.1 tiles",
        "",
        "Each added equation is one SVD separable component. The table shows the minimum rank that meets a 5% relative weight-error limit after retaining the requested fraction of residual entries exactly.",
        "Output error is measured on 64 random activation vectors. Factor storage is FP16; retained residual corrections are FP32 with a bitset index.",
        "",
    ]
    for matrix in results["matrices"]:
        lines.extend([
            f"## Layer {matrix['layer']} / {matrix['projection']}",
            "",
            "| Equation capture | Residual budget | Rank-one equations | Encoded KB | vs FP16 | vs native MXFP4 | Weight error | Activation output error |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for stage in matrix["stages"]:
            if not stage.get("rank_one_equations"):
                lines.append(
                    f"| {stage['equation_capture_fraction']:.0%} | {stage['residual_budget_fraction']:.0%} | not reached | — | — | — | — | — |"
                )
                continue
            lines.append(
                f"| {stage['equation_capture_fraction']:.0%} | {stage['residual_budget_fraction']:.0%} | "
                f"{stage['rank_one_equations']} | {stage['encoded_bytes']/1024:.2f} | "
                f"{stage['storage_ratio_vs_fp16']:.3f}x | {stage['storage_ratio_vs_native_mxfp4']:.3f}x | "
                f"{stage['relative_weight_error_after_residual_omission']:.2%} | "
                f"{stage['relative_activation_output_error_after_residual_omission']:.2%} |"
            )
        lines.append("")
    Path("kimi_progressive_svd_results.md").write_text("\n".join(lines))
    print(json.dumps({
        "result_file": "kimi_progressive_svd_results.json",
        "matrices_tested": len(results["matrices"]),
        "all_matrices_reached_all_budgets": all(
            matrix["all_budgets_reached"] for matrix in results["matrices"]
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
