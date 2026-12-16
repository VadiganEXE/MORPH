"""Progressive 2-D Haar-wavelet equation expansion on ten real Kimi K3.1 tiles.

Each retained coefficient is one separable Haar basis equation:
  E_kl(i,j) = c_kl * H[k,i] * H[l,j]
H is a fixed orthonormal Haar basis generated from dimensions; it is not stored.
Coefficients are added in descending magnitude, and the residual is recomputed
at each 5/10/20/50/70/85/95 percent equation-coverage checkpoint.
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


COVERAGE = (0.05, 0.10, 0.20, 0.50, 0.70, 0.85, 0.95)
RESIDUAL_BUDGET = 0.05
ERROR_LIMIT = 0.05
TILE = 256


def haar_matrix(n: int) -> torch.Tensor:
    if n < 2 or n & (n - 1):
        raise ValueError("Haar basis size must be a power of two")
    basis = torch.zeros((n, n), dtype=torch.float32)
    basis[0].fill_(1.0 / math.sqrt(n))
    row = 1
    block_size = n
    while block_size >= 2:
        half = block_size // 2
        scale = 1.0 / math.sqrt(block_size)
        for start in range(0, n, block_size):
            basis[row, start:start + half] = scale
            basis[row, start + half:start + block_size] = -scale
            row += 1
        block_size //= 2
    if row != n:
        raise AssertionError(f"incorrect Haar basis row count: {row}")
    return basis


def add_sparse_spectral_terms(
    spectral_output: torch.Tensor,
    activation_frequency: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    if indices.numel() == 0:
        return spectral_output
    output_frequency = torch.div(indices, TILE, rounding_mode="floor")
    input_frequency = indices.remainder(TILE)
    contributions = activation_frequency.index_select(1, input_frequency) * values.unsqueeze(0)
    spectral_output = spectral_output.clone()
    spectral_output.index_add_(1, output_frequency, contributions)
    return spectral_output


def main() -> None:
    torch.set_num_threads(1)
    basis = haar_matrix(TILE)
    if not torch.allclose(basis @ basis.T, torch.eye(TILE), atol=2e-5, rtol=2e-5):
        raise AssertionError("Haar basis is not orthonormal")
    path = hf_hub_download(repo_id=REPO, filename=BUNDLE, repo_type="model")
    results = {
        "dataset": REPO,
        "bundle": BUNDLE,
        "tile_shape": [TILE, TILE],
        "equation_coverages": list(COVERAGE),
        "residual_budget_fraction": RESIDUAL_BUDGET,
        "error_limit": ERROR_LIMIT,
        "equation": "E_kl(i,j) = c_kl * H[k,i] * H[l,j]",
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
            coefficient_matrix = basis @ weight @ basis.T
            flat = coefficient_matrix.reshape(-1)
            order = torch.argsort(flat.abs(), descending=True)
            x = torch.randn(16, TILE, dtype=torch.float32)
            reference = F.linear(x, weight)
            activation_frequency = x @ basis.T
            original_norm = float(weight.norm().clamp_min(1e-30))
            native_bytes = weight.numel() // 2 + weight.numel() // 32
            fp16_bytes = weight.numel() * 2
            stages = []

            for coverage in COVERAGE:
                equation_count = max(1, math.floor(weight.numel() * coverage))
                equation_indices = order[:equation_count]
                equation_values = flat.index_select(0, equation_indices).half().float()

                residual = coefficient_matrix.clone().reshape(-1)
                residual[equation_indices] -= equation_values
                residual = residual.reshape(TILE, TILE)
                residual_flat = residual.reshape(-1)
                residual_count = min(
                    residual_flat.numel(),
                    math.ceil(weight.numel() * RESIDUAL_BUDGET),
                )
                residual_values_abs, residual_indices = torch.topk(
                    residual_flat.abs(), residual_count, sorted=False
                )
                residual_values = residual_flat.index_select(0, residual_indices)
                omitted = residual.clone().reshape(-1)
                omitted[residual_indices] = 0.0
                omitted = omitted.reshape(TILE, TILE)

                weight_error = float(omitted.norm()) / original_norm
                spectral_output = torch.zeros_like(activation_frequency)
                spectral_output = add_sparse_spectral_terms(
                    spectral_output, activation_frequency,
                    equation_indices, equation_values,
                )
                spectral_output = add_sparse_spectral_terms(
                    spectral_output, activation_frequency,
                    residual_indices, residual_values,
                )
                actual = spectral_output @ basis
                output_error = float(
                    (actual - reference).norm() / reference.norm().clamp_min(1e-12)
                )

                equation_bitmap_bytes = (weight.numel() + 7) // 8
                residual_bitmap_bytes = (weight.numel() + 7) // 8 if residual_count else 0
                equation_value_bytes = equation_count * 2
                residual_value_bytes = residual_count * 4
                encoded_bytes = (
                    28 + equation_bitmap_bytes + equation_value_bytes
                    + residual_bitmap_bytes + residual_value_bytes
                )
                stages.append({
                    "equation_coverage_fraction": coverage,
                    "equation_count": equation_count,
                    "residual_budget_fraction": residual_count / weight.numel(),
                    "residual_values_retained": residual_count,
                    "relative_weight_error": weight_error,
                    "relative_activation_output_error": output_error,
                    "equation_value_bytes_fp16": equation_value_bytes,
                    "residual_value_bytes_fp32": residual_value_bytes,
                    "equation_bitmap_bytes": equation_bitmap_bytes,
                    "residual_bitmap_bytes": residual_bitmap_bytes,
                    "encoded_bytes": encoded_bytes,
                    "storage_ratio_vs_fp16": fp16_bytes / encoded_bytes,
                    "storage_ratio_vs_native_mxfp4": native_bytes / encoded_bytes,
                    "meets_5pct_both_errors": weight_error <= ERROR_LIMIT and output_error <= ERROR_LIMIT,
                })

            result = {
                "layer": layer,
                "projection": projection,
                "source_matrix_shape": list(full_weight.shape),
                "tile_origin": [0, 0],
                "tile_shape": [TILE, TILE],
                "native_mxfp4_tile_bytes_estimate": native_bytes,
                "fp16_tile_bytes": fp16_bytes,
                "stages": stages,
            }
            results["matrices"].append(result)
            print(json.dumps({
                "completed": len(results["matrices"]),
                "matrix": f"layer={layer} projection={projection}",
                "stages_meeting_error": [
                    stage["equation_coverage_fraction"]
                    for stage in stages if stage["meets_5pct_both_errors"]
                ],
            }), flush=True)

    Path("kimi_progressive_haar_results.json").write_text(json.dumps(results, indent=2))
    lines = [
        "# MORPH — progressive Haar equations on real Kimi K3.1 tiles",
        "",
        "One equation is one separable Haar basis term. The top-magnitude coefficient terms are added incrementally; up to 5% of matrix positions are retained as exact FP32 residual corrections in the transformed basis.",
        "Both relative weight error and activation-output error are measured.",
        "",
    ]
    for matrix in results["matrices"]:
        lines.extend([
            f"## Layer {matrix['layer']} / {matrix['projection']}",
            "",
            "| Equation coverage | Equations | Residual values | Encoded KB | vs FP16 | vs native MXFP4 | Weight error | Output error | Meets 5% |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ])
        for stage in matrix["stages"]:
            lines.append(
                f"| {stage['equation_coverage_fraction']:.0%} | {stage['equation_count']} | "
                f"{stage['residual_values_retained']} | {stage['encoded_bytes']/1024:.2f} | "
                f"{stage['storage_ratio_vs_fp16']:.3f}x | {stage['storage_ratio_vs_native_mxfp4']:.3f}x | "
                f"{stage['relative_weight_error']:.2%} | {stage['relative_activation_output_error']:.2%} | "
                f"{'yes' if stage['meets_5pct_both_errors'] else 'no'} |"
            )
        lines.append("")
    Path("kimi_progressive_haar_results.md").write_text("\n".join(lines))
    print(json.dumps({
        "result_file": "kimi_progressive_dct_results.json",
        "matrices_tested": len(results["matrices"]),
        "all_stages_meet_5pct": all(
            stage["meets_5pct_both_errors"]
            for matrix in results["matrices"] for stage in matrix["stages"]
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
