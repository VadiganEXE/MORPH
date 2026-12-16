"""Progressive equation discovery on ten real Kimi K3.1 weight tiles.

Each tile is fitted once. A callback records the same greedy residual-peeling
run as it crosses 5/10/20/50/70/85/95 percent of matrix positions. Residual
values are retained; the reported error is what would remain if that residual
were omitted.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from kimi_real_weights import BUNDLE, LAYERS_AND_PROJECTIONS, REPO, decode_mxfp4
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from morph import fit_equation_cover


TARGETS = (0.05, 0.10, 0.20, 0.50, 0.70, 0.85, 0.95)
TILE = 256


def relative_output_error(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> float:
    reference = F.linear(x, weight)
    error = F.linear(x, residual)
    return float(error.float().norm() / reference.float().norm().clamp_min(1e-12))


def main() -> None:
    torch.set_num_threads(1)
    path = hf_hub_download(repo_id=REPO, filename=BUNDLE, repo_type="model")
    output = {
        "dataset": REPO,
        "bundle": BUNDLE,
        "tile_shape": [TILE, TILE],
        "target_position_coverage": list(TARGETS),
        "method": "one greedy fit per tile; residual peeled incrementally and retained; seven ordered energy checkpoints",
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
            weight = decode_mxfp4(
                f.get_tensor(packed_key), f.get_tensor(scale_key)
            ).contiguous()
            tile = weight[:TILE, :TILE].contiguous()
            x = torch.randn(64, TILE, dtype=torch.float32)
            reference = F.linear(x, tile.float())
            captured: dict[float, dict] = {}

            def on_progress(metrics, residual, equations):
                for target in TARGETS:
                    if target not in captured and metrics["represented_position_fraction"] >= target:
                        output_error = relative_output_error(x, residual, tile.float())
                        captured[target] = {
                            "target_position_coverage": target,
                            "reached": True,
                            "achieved_position_coverage": metrics["represented_position_fraction"],
                            "explained_energy_fraction": metrics["explained_energy_fraction"],
                            "residual_l2_fraction": metrics["residual_l2_fraction"],
                            "residual_nonzero_fraction": metrics["residual_nonzero_fraction"],
                            "equation_count": metrics["equation_count"],
                            "equation_parameters": metrics["equation_parameters"],
                            "candidate_count": metrics["candidate_count"],
                            "output_error_if_residual_omitted": output_error,
                        }

            operator, report = fit_equation_cover(
                tile,
                degree=1,
                moduli=(2, 3, 5),
                max_equations=48,
                target_residual_fraction=0.05,
                progress_callback=on_progress,
            )
            reconstructed = operator.dense_weight().float()
            exact_reconstruction_error = float(
                (reconstructed - tile.float()).norm()
                / tile.float().norm().clamp_min(1e-12)
            )
            direct_output = operator(x)
            direct_output_error = float(
                (direct_output.float() - reference).norm()
                / reference.norm().clamp_min(1e-12)
            )
            rows = []
            for target in TARGETS:
                rows.append(captured.get(target, {
                    "target_position_coverage": target,
                    "reached": False,
                }))
            result = {
                "layer": layer,
                "projection": projection,
                "source_matrix_shape": list(weight.shape),
                "tile_origin": [0, 0],
                "tile_shape": list(tile.shape),
                "targets": rows,
                "final": {
                    "reached_95_percent_position_coverage": 0.95 in captured,
                    "achieved_position_coverage": (
                        captured[0.95]["achieved_position_coverage"]
                        if 0.95 in captured else
                        max((x["achieved_position_coverage"] for x in captured.values()), default=0.0)
                    ),
                    "equation_count": report.equation_count,
                    "residual_values": report.residual_values,
                    "residual_fraction": report.residual_fraction,
                    "storage_ratio": report.storage_ratio,
                    "exact_reconstruction_relative_error": exact_reconstruction_error,
                    "direct_operator_relative_output_error": direct_output_error,
                    "fit_seconds": report.fit_seconds,
                },
            }
            output["matrices"].append(result)
            print(json.dumps({
                "completed": len(output["matrices"]),
                "matrix": f"layer={layer} projection={projection}",
                "final": result["final"],
                "targets_reached": [x for x in TARGETS if x in captured],
            }), flush=True)

    Path("kimi_progressive_equation_results.json").write_text(json.dumps(output, indent=2))
    lines = [
        "# MORPH — progressive equations on real Kimi K3.1 weight tiles",
        "",
        "Each row is a checkpoint from one incremental greedy fit, not an independent refit. Coverage means the fraction of original matrix positions whose residual has been driven to zero.",
        "Residuals are retained. Output error column measures the error if the residual were omitted.",
        f"Source: {REPO} / {BUNDLE}; tile: {TILE}×{TILE}; ten actual weight tiles.",
        "",
    ]
    for matrix in output["matrices"]:
        lines.extend([
            f"## Layer {matrix['layer']} / {matrix['projection']}",
            "",
            "| Target position coverage | Achieved position coverage | Explained energy | Residual L2 if omitted | Output error if residual omitted | Residual nonzeros | Equations | Equation coefficients |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|"
        ])
        for row in matrix["targets"]:
            if row.get("reached"):
                lines.append(
                    f"| {row['target_position_coverage']:.0%} | {row['achieved_position_coverage']:.2%} | "
                    f"{row['explained_energy_fraction']:.2%} | {row['residual_l2_fraction']:.2%} | "
                    f"{row['output_error_if_residual_omitted']:.2%} | {row['residual_nonzero_fraction']:.2%} | "
                    f"{row['equation_count']} | {row['equation_parameters']} |"
                )
            else:
                lines.append(f"| {row['target_position_coverage']:.0%} | not reached | — | — | — | — | — | — |")
        final = matrix["final"]
        lines.extend([
            "",
            f"Final: {final['equation_count']} equations; residual nonzeros {final['residual_fraction']:.2%}; "
            f"storage ratio {final['storage_ratio']:.3f}x; exact reconstruction error "
            f"{final['exact_reconstruction_relative_error']:.3e}; direct output error "
            f"{final['direct_operator_relative_output_error']:.3e}; "
            f"fit {final['fit_seconds']:.1f}s.",
            "",
        ])
    Path("kimi_progressive_equation_results.md").write_text("\n".join(lines))
    print(json.dumps({
        "result_file": "kimi_progressive_equation_results.json",
        "matrices_tested": len(output["matrices"]),
        "all_matrices_reached_95": all(
            m["final"]["reached_95_percent_position_coverage"] for m in output["matrices"]
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
