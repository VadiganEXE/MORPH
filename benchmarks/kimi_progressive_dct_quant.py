"""Progressive DCT equations with MXFP4-quantized equation coefficients.

The fixed orthonormal DCT basis is generated from dimensions. Selected spectral
coefficients are stored as packed E2M1 nibbles with one FP16 scale per group of
32. The remaining 5% residual correction values are kept as FP32.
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
GROUP_SIZE = 32
CODEBOOK = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dct_matrix(n: int) -> torch.Tensor:
    frequency = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    position = torch.arange(n, dtype=torch.float32).unsqueeze(0)
    basis = torch.cos(math.pi * (2.0 * position + 1.0) * frequency / (2.0 * n))
    basis[0] *= math.sqrt(1.0 / n)
    basis[1:] *= math.sqrt(2.0 / n)
    return basis


def quantize_e2m1(values: torch.Tensor) -> tuple[torch.Tensor, int]:
    flat = values.float().reshape(-1)
    padded_count = math.ceil(flat.numel() / GROUP_SIZE) * GROUP_SIZE
    padded = torch.zeros(padded_count, dtype=torch.float32)
    padded[:flat.numel()] = flat
    groups = padded.reshape(-1, GROUP_SIZE)
    scales = groups.abs().amax(dim=1) / 6.0
    scales = torch.where(scales > 0, scales, torch.ones_like(scales))
    normalized = groups / scales[:, None]
    distances = (normalized[:, :, None] - CODEBOOK[None, None, :]).abs()
    codes = distances.argmin(dim=-1).to(torch.uint8)
    decoded = CODEBOOK[codes.long()] * scales[:, None]
    decoded = decoded.reshape(-1)[:flat.numel()]
    packed = codes.reshape(-1)
    if packed.numel() % 2:
        packed = torch.cat((packed, torch.zeros(1, dtype=torch.uint8)))
    packed_bytes = packed[0::2] | (packed[1::2] << 4)
    # Scales are stored as FP16; count the actual packed code and scale bytes.
    stored_bytes = packed_bytes.numel() + scales.to(torch.float16).numel() * 2
    return decoded.reshape(values.shape), stored_bytes


def add_sparse_terms(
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
    basis = dct_matrix(TILE)
    if not torch.allclose(basis @ basis.T, torch.eye(TILE), atol=2e-5, rtol=2e-5):
        raise AssertionError("DCT basis is not orthonormal")
    path = hf_hub_download(repo_id=REPO, filename=BUNDLE, repo_type="model")
    results = {
        "dataset": REPO,
        "bundle": BUNDLE,
        "tile_shape": [TILE, TILE],
        "equation_coverages": list(COVERAGE),
        "residual_budget_fraction": RESIDUAL_BUDGET,
        "coefficient_format": "E2M1 packed nibbles with FP16 group-of-32 scales",
        "error_limit": ERROR_LIMIT,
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
            coefficients = basis @ weight @ basis.T
            flat = coefficients.reshape(-1)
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
                equation_indices = order[:equation_count].sort().values
                exact_equation_values = flat.index_select(0, equation_indices)
                equation_values, equation_value_bytes = quantize_e2m1(exact_equation_values)

                residual = coefficients.clone().reshape(-1)
                residual[equation_indices] -= equation_values
                residual = residual.reshape(TILE, TILE)
                residual_flat = residual.reshape(-1)
                residual_count = min(
                    residual_flat.numel(),
                    math.ceil(weight.numel() * RESIDUAL_BUDGET),
                )
                _, residual_indices = torch.topk(
                    residual_flat.abs(), residual_count, sorted=False
                )
                residual_values = residual_flat.index_select(0, residual_indices)
                omitted = residual.clone().reshape(-1)
                omitted[residual_indices] = 0.0
                omitted = omitted.reshape(TILE, TILE)

                weight_error = float(omitted.norm()) / original_norm
                spectral_output = torch.zeros_like(activation_frequency)
                spectral_output = add_sparse_terms(
                    spectral_output, activation_frequency,
                    equation_indices, equation_values,
                )
                spectral_output = add_sparse_terms(
                    spectral_output, activation_frequency,
                    residual_indices, residual_values,
                )
                actual = spectral_output @ basis
                output_error = float(
                    (actual - reference).norm() / reference.norm().clamp_min(1e-12)
                )

                bitmap_bytes = (weight.numel() + 7) // 8
                residual_value_bytes = residual_count * 4
                encoded_bytes = 28 + bitmap_bytes + equation_value_bytes + bitmap_bytes + residual_value_bytes
                stages.append({
                    "equation_coverage_fraction": coverage,
                    "equation_count": equation_count,
                    "residual_values_retained": residual_count,
                    "equation_value_bytes_e2m1": equation_value_bytes,
                    "residual_value_bytes_fp32": residual_value_bytes,
                    "support_bitmap_bytes": bitmap_bytes,
                    "encoded_bytes": encoded_bytes,
                    "storage_ratio_vs_fp16": fp16_bytes / encoded_bytes,
                    "storage_ratio_vs_native_mxfp4": native_bytes / encoded_bytes,
                    "relative_weight_error": weight_error,
                    "relative_activation_output_error": output_error,
                    "meets_5pct_both_errors": weight_error <= ERROR_LIMIT and output_error <= ERROR_LIMIT,
                })

            matrix_result = {
                "layer": layer,
                "projection": projection,
                "source_matrix_shape": list(full_weight.shape),
                "tile_shape": [TILE, TILE],
                "native_mxfp4_tile_bytes_estimate": native_bytes,
                "fp16_tile_bytes": fp16_bytes,
                "stages": stages,
            }
            results["matrices"].append(matrix_result)
            print(json.dumps({
                "completed": len(results["matrices"]),
                "matrix": f"layer={layer} projection={projection}",
                "stages_meeting_error": [
                    s["equation_coverage_fraction"] for s in stages if s["meets_5pct_both_errors"]
                ],
            }), flush=True)

    Path("kimi_progressive_dct_quant_results.json").write_text(json.dumps(results, indent=2))
    lines = [
        "# MORPH — DCT equations with MXFP4 coefficient storage",
        "",
        "DCT coefficient equations are stored as E2M1 nibbles with FP16 group scales. The 5% residual budget is retained as FP32 correction values. Both weight and activation-output error must be at most 5%.",
        "",
    ]
    for matrix in results["matrices"]:
        lines.extend([
            f"## Layer {matrix['layer']} / {matrix['projection']}",
            "",
            "| Equation coverage | Encoded KB | vs FP16 | vs native MXFP4 | Weight error | Output error | Meets 5% |",
            "|---:|---:|---:|---:|---:|---:|:---:|",
        ])
        for s in matrix["stages"]:
            lines.append(
                f"| {s['equation_coverage_fraction']:.0%} | {s['encoded_bytes']/1024:.2f} | "
                f"{s['storage_ratio_vs_fp16']:.3f}x | {s['storage_ratio_vs_native_mxfp4']:.3f}x | "
                f"{s['relative_weight_error']:.2%} | {s['relative_activation_output_error']:.2%} | "
                f"{'yes' if s['meets_5pct_both_errors'] else 'no'} |"
            )
        lines.append("")
    Path("kimi_progressive_dct_quant_results.md").write_text("\n".join(lines))
    print(json.dumps({
        "result_file": "kimi_progressive_dct_quant_results.json",
        "matrices_tested": len(results["matrices"]),
        "all_stages_meet_5pct": all(
            s["meets_5pct_both_errors"] for m in results["matrices"] for s in m["stages"]
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
