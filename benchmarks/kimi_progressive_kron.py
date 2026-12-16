"""Progressive Kronecker-product equations on ten real Kimi K3.1 tiles.

The matrix is reshaped into a 4-D tensor and rearranged so each rank-one
component of its SVD maps to one Kronecker equation A_k ⊗ B_k. Components
are added one at a time; the residual is recomputed and sparsely retained.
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
R1 = R2 = C1 = C2 = 16


def rearrange_for_kron(weight: torch.Tensor) -> torch.Tensor:
    return weight.reshape(R1, R2, C1, C2).permute(0, 2, 1, 3).reshape(R1 * C1, R2 * C2)


def direct_kron_projection(x: torch.Tensor, factors: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    batch = x.shape[0]
    source = x.reshape(batch, C1, C2)
    output = x.new_zeros((batch, R1, R2))
    for left, right in factors:
        intermediate = source @ right.T
        component = (intermediate.transpose(1, 2) @ left.T).transpose(1, 2)
        output.add_(component)
    return output.reshape(batch, R1 * R2)


def add_sparse_residual(
    output: torch.Tensor,
    x: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    if indices.numel() == 0:
        return output
    out_indices = torch.div(indices, TILE, rounding_mode="floor")
    in_indices = indices.remainder(TILE)
    contributions = x.index_select(1, in_indices) * values.unsqueeze(0)
    output = output.clone()
    output.index_add_(1, out_indices, contributions)
    return output


def sanity_check_direct_projection() -> None:
    torch.manual_seed(7)
    x = torch.randn(3, TILE)
    left = torch.randn(R1, C1)
    right = torch.randn(R2, C2)
    actual = direct_kron_projection(x, [(left, right)])
    expected = F.linear(x, torch.kron(left, right))
    if not torch.allclose(actual, expected, atol=3e-5, rtol=3e-5):
        raise AssertionError("direct Kronecker equation evaluator disagrees with dense projection")


def main() -> None:
    torch.set_num_threads(1)
    sanity_check_direct_projection()
    path = hf_hub_download(repo_id=REPO, filename=BUNDLE, repo_type="model")
    results = {
        "dataset": REPO,
        "bundle": BUNDLE,
        "tile_shape": [TILE, TILE],
        "tensorization": [R1, R2, C1, C2],
        "residual_budgets": list(RESIDUAL_BUDGETS),
        "relative_weight_and_output_error_limit": ERROR_LIMIT,
        "equation": "E_k(i1,i2,j1,j2) = A_k(i1,j1) * B_k(i2,j2)",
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
            count = weight.numel()
            original_norm = float(weight.norm().clamp_min(1e-30))
            native_bytes = count // 2 + count // 32
            fp16_bytes = count * 2
            x = torch.randn(16, TILE, dtype=torch.float32)
            reference = F.linear(x, weight)

            u, singular, vh = torch.linalg.svd(
                rearrange_for_kron(weight), full_matrices=False
            )
            approximation = torch.zeros_like(weight)
            factors: list[tuple[torch.Tensor, torch.Tensor]] = []
            equation_output = torch.zeros_like(reference)
            activation_source = x.reshape(x.shape[0], C1, C2)
            found: dict[float, dict] = {}

            for component in range(min(u.shape[1], vh.shape[0])):
                root = singular[component].clamp_min(0).sqrt()
                left = (u[:, component].reshape(R1, C1) * root).to(torch.float16).float()
                right = (vh[component, :].reshape(R2, C2) * root).to(torch.float16).float()
                factors.append((left, right))
                approximation.add_(torch.kron(left, right))
                intermediate = activation_source @ right.T
                component_output = (intermediate.transpose(1, 2) @ left.T).transpose(1, 2)
                equation_output.add_(component_output.reshape_as(equation_output))
                residual = weight - approximation
                flat = residual.reshape(-1)
                residual_energy = float(flat.square().sum())

                for budget in RESIDUAL_BUDGETS:
                    if budget in found:
                        continue
                    retained_count = min(count, max(1, math.ceil(count * budget)))
                    top_values, top_indices = torch.topk(
                        flat.abs(), retained_count, sorted=False
                    )
                    retained_energy = float(top_values.square().sum())
                    omitted_energy = max(0.0, residual_energy - retained_energy)
                    weight_error = math.sqrt(omitted_energy) / original_norm
                    if weight_error > ERROR_LIMIT:
                        continue

                    stored_values = flat.index_select(0, top_indices)
                    corrected_output = add_sparse_residual(
                        equation_output, x, top_indices, stored_values
                    )
                    activation_error = float(
                        (corrected_output - reference).norm()
                        / reference.norm().clamp_min(1e-12)
                    )
                    if activation_error > ERROR_LIMIT:
                        continue

                    rank = component + 1
                    factor_parameters = rank * (R1 * C1 + R2 * C2)
                    factor_bytes = factor_parameters * 2
                    bitmap_bytes = (count + 7) // 8
                    residual_value_bytes = retained_count * 4
                    encoded_bytes = 28 + factor_bytes + bitmap_bytes + residual_value_bytes
                    found[budget] = {
                        "equation_capture_fraction": 1.0 - budget,
                        "residual_budget_fraction": budget,
                        "kronecker_equations": rank,
                        "factor_parameters": factor_parameters,
                        "factor_bytes_fp16": factor_bytes,
                        "residual_values_retained": retained_count,
                        "residual_bitmap_bytes": bitmap_bytes,
                        "residual_value_bytes_fp32": residual_value_bytes,
                        "encoded_bytes": encoded_bytes,
                        "storage_ratio_vs_fp16": fp16_bytes / encoded_bytes,
                        "storage_ratio_vs_native_mxfp4": native_bytes / encoded_bytes,
                        "relative_weight_error": weight_error,
                        "relative_activation_output_error": activation_error,
                        "unpruned_residual_l2_fraction": float(residual.norm()) / original_norm,
                    }

                if len(found) == len(RESIDUAL_BUDGETS):
                    break

            stages = [
                found.get(budget, {
                    "equation_capture_fraction": 1.0 - budget,
                    "residual_budget_fraction": budget,
                    "reached": False,
                })
                for budget in RESIDUAL_BUDGETS
            ]
            matrix_result = {
                "layer": layer,
                "projection": projection,
                "source_matrix_shape": list(full_weight.shape),
                "tile_origin": [0, 0],
                "tile_shape": [TILE, TILE],
                "native_mxfp4_tile_bytes_estimate": native_bytes,
                "fp16_tile_bytes": fp16_bytes,
                "stages": stages,
                "all_budgets_reached": len(found) == len(RESIDUAL_BUDGETS),
            }
            results["matrices"].append(matrix_result)
            print(json.dumps({
                "completed": len(results["matrices"]),
                "matrix": f"layer={layer} projection={projection}",
                "stages_reached": [1.0 - b for b in RESIDUAL_BUDGETS if b in found],
                "stage_equations": {
                    f"{1.0-b:.0%}_capture": found[b]["kronecker_equations"]
                    for b in RESIDUAL_BUDGETS if b in found
                },
            }), flush=True)

    Path("kimi_progressive_kron_results.json").write_text(json.dumps(results, indent=2))
    lines = [
        "# MORPH — progressive Kronecker equations on real Kimi K3.1 tiles",
        "",
        "Each equation is one Kronecker product A ⊗ B. Residual corrections are retained as FP32 values with a bitset index. Both relative weight error and activation-output error must be at most 5%.",
        "",
    ]
    for matrix in results["matrices"]:
        lines.extend([
            f"## Layer {matrix['layer']} / {matrix['projection']}",
            "",
            "| Equation capture | Residual budget | Kronecker equations | Encoded KB | vs FP16 | vs native MXFP4 | Weight error | Output error |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for stage in matrix["stages"]:
            if not stage.get("kronecker_equations"):
                lines.append(
                    f"| {stage['equation_capture_fraction']:.0%} | {stage['residual_budget_fraction']:.0%} | not reached | — | — | — | — | — |"
                )
            else:
                lines.append(
                    f"| {stage['equation_capture_fraction']:.0%} | {stage['residual_budget_fraction']:.0%} | "
                    f"{stage['kronecker_equations']} | {stage['encoded_bytes']/1024:.2f} | "
                    f"{stage['storage_ratio_vs_fp16']:.3f}x | {stage['storage_ratio_vs_native_mxfp4']:.3f}x | "
                    f"{stage['relative_weight_error']:.2%} | {stage['relative_activation_output_error']:.2%} |"
                )
        lines.append("")
    Path("kimi_progressive_kron_results.md").write_text("\n".join(lines))
    print(json.dumps({
        "result_file": "kimi_progressive_kron_results.json",
        "matrices_tested": len(results["matrices"]),
        "all_matrices_reached_all_budgets": all(
            m["all_budgets_reached"] for m in results["matrices"]
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
