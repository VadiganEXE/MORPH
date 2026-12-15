"""Benchmark MORPH on ten real Kimi K3.1 expert matrices.

Downloads one public expert-index slice bundle (1.61 GB), decodes original
MXFP4 E2M1 + E8M0 group scales, and runs rank sweeps with a 5% exact residual
budget. Reports storage against both FP16 and the source MXFP4+scale bytes.
"""
from __future__ import annotations

import json
import statistics
import time
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from morph.low_rank import LowRankResidualLinear, fit_low_rank_residual


REPO = "AlephFunk/Kimi-K3.1-Pro-expert-slices-0-15"
BUNDLE = "bundles/expert-00.safetensors"
RANKS = (16, 32, 64, 128)
LAYERS_AND_PROJECTIONS = (
    (1, "w1"), (1, "w2"), (1, "w3"),
    (10, "w1"), (10, "w2"), (10, "w3"),
    (11, "w1"), (11, "w2"), (11, "w3"),
    (12, "w1"),
)


def decode_mxfp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise TypeError("Kimi expert packed weights and E8M0 scales must be uint8")
    low = packed.bitwise_and(0x0F)
    high = packed.bitwise_right_shift(4)
    codes = torch.stack((low, high), dim=-1).reshape(packed.shape[0], -1).long()
    codebook = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    values = codebook[codes]
    expanded_scales = torch.pow(2.0, scales.to(torch.float32) - 127.0)
    expanded_scales = expanded_scales.repeat_interleave(32, dim=1)
    if expanded_scales.shape != values.shape:
        raise ValueError(
            f"scale expansion {tuple(expanded_scales.shape)} != matrix {tuple(values.shape)}"
        )
    result = values * expanded_scales
    if not torch.isfinite(result).all():
        raise ValueError("MXFP4 decoder produced non-finite values")
    return result.to(torch.float16)


def median_ms(fn, repeats: int = 11) -> float:
    for _ in range(3):
        fn()
    values = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        values.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(values)


def main() -> None:
    torch.set_num_threads(1)
    path = hf_hub_download(repo_id=REPO, filename=BUNDLE, repo_type="model")
    output = {
        "dataset": REPO,
        "bundle": BUNDLE,
        "source_precision": "MXFP4 E2M1 + E8M0 group-32 scales",
        "residual_budget": 0.05,
        "rank_sweep": list(RANKS),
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
            packed = f.get_tensor(packed_key)
            scales = f.get_tensor(scale_key)
            weight = decode_mxfp4(packed, scales).contiguous()
            native_bytes = packed.numel() + scales.numel()
            nibbles = torch.stack(
                (packed.bitwise_and(0x0F), packed.bitwise_right_shift(4)), dim=-1
            ).reshape(-1).long()
            code_counts = torch.bincount(nibbles, minlength=16).to(torch.float64)
            code_probabilities = code_counts / code_counts.sum()
            code_entropy = float(
                -(code_probabilities[code_probabilities > 0] *
                  torch.log2(code_probabilities[code_probabilities > 0])).sum()
            )
            scale_counts = torch.bincount(scales.reshape(-1).long(), minlength=256).to(torch.float64)
            scale_probabilities = scale_counts / scale_counts.sum()
            scale_entropy = float(
                -(scale_probabilities[scale_probabilities > 0] *
                  torch.log2(scale_probabilities[scale_probabilities > 0])).sum()
            )
            source_payload = bytes(packed.contiguous().untyped_storage()) + bytes(scales.contiguous().untyped_storage())
            zlib_bytes = len(zlib.compress(source_payload, level=9))
            matrix = {
                "layer": layer,
                "projection": projection,
                "shape": list(weight.shape),
                "native_mxfp4_bytes": native_bytes,
                "fp16_bytes": weight.numel() * 2,
                "e2m1_symbol_entropy_bits_per_weight": code_entropy,
                "e8m0_scale_entropy_bits_per_scale": scale_entropy,
                "independent_symbol_entropy_estimate_bits_per_weight": code_entropy + scale_entropy / 32.0,
                "zlib_lossless_bytes": zlib_bytes,
                "zlib_lossless_ratio_vs_native": native_bytes / max(zlib_bytes, 1),
                "ranks": [],
            }
            x = torch.randn(32, weight.shape[1], dtype=torch.float16)
            reference = F.linear(x, weight)
            for rank in RANKS:
                operator, report = fit_low_rank_residual(
                    weight,
                    rank=rank,
                    residual_fraction=0.05,
                    oversample=16,
                    power_iterations=2,
                    seed=20261215 + layer * 17 + rank,
                )
                payload = operator.to_bytes()
                restored = LowRankResidualLinear.from_bytes(payload)
                actual = restored(x)
                output_error = float(
                    (actual.float() - reference.float()).norm()
                    / reference.float().norm().clamp_min(1e-12)
                )
                row = {
                    "rank": rank,
                    "factor_parameters": report.factor_parameters,
                    "residual_values": report.retained_residual_values,
                    "residual_fraction": report.residual_fraction,
                    "encoded_bytes": len(payload),
                    "serialization_bytes_match_report": len(payload) == report.encoded_bytes,
                    "storage_ratio_vs_fp16": report.original_bytes / len(payload),
                    "storage_ratio_vs_native_mxfp4": native_bytes / len(payload),
                    "relative_weight_error": report.relative_weight_error,
                    "relative_activation_output_error": output_error,
                    "fit_seconds": report.fit_seconds,
                }
                if rank == 64:
                    row["latency_ms"] = {}
                    for batch in (1, 16, 64):
                        batch_x = x[:batch]
                        dense_ms = median_ms(lambda: F.linear(batch_x, weight))
                        morph_ms = median_ms(lambda: restored(batch_x))
                        row["latency_ms"][str(batch)] = {
                            "dense": dense_ms,
                            "morph": morph_ms,
                            "speedup": dense_ms / max(morph_ms, 1e-12),
                        }
                matrix["ranks"].append(row)
            output["matrices"].append(matrix)
            print(json.dumps({
                "completed": len(output["matrices"]),
                "matrix": f"layer={layer} projection={projection}",
                "shape": list(weight.shape),
                "rank64": next(r for r in matrix["ranks"] if r["rank"] == 64),
            }), flush=True)

    Path("kimi_real_weight_results.json").write_text(json.dumps(output, indent=2))
    report_lines = [
        "# MORPH — ten real Kimi K3.1 expert matrices",
        "",
        "Source: expert index 0; decoded original MXFP4 E2M1 + E8M0 scales.",
        "Residual budget: retain largest 5% of post-factorization residual entries in FP32.",
        "",
    ]
    for matrix in output["matrices"]:
        report_lines.extend([
            f"## Layer {matrix['layer']} / {matrix['projection']} — {matrix['shape']}",
            "",
            f"Native={matrix['native_mxfp4_bytes'] / 1e6:.3f} MB; "
            f"E2M1 entropy={matrix['e2m1_symbol_entropy_bits_per_weight']:.3f} bits/value; "
            f"E8M0 entropy={matrix['e8m0_scale_entropy_bits_per_scale']:.3f} bits/scale; "
            f"zlib={matrix['zlib_lossless_bytes'] / 1e6:.3f} MB.",
            "",
            "| Rank | Serialized MB | vs native MXFP4 | Weight rel. error | Activation rel. error | Batch-1 speedup | Batch-16 speedup | Batch-64 speedup |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in matrix["ranks"]:
            latency = row.get("latency_ms", {})
            speedups = [latency.get(str(batch), {}).get("speedup") for batch in (1, 16, 64)]
            cells = [
                str(row["rank"]),
                f"{row['encoded_bytes'] / 1e6:.3f}",
                f"{row['storage_ratio_vs_native_mxfp4']:.3f}x",
                f"{row['relative_weight_error']:.6f}",
                f"{row['relative_activation_output_error']:.6f}",
            ] + [f"{value:.3f}x" if value is not None else "—" for value in speedups]
            report_lines.append("| " + " | ".join(cells) + " |")
        report_lines.append("")
    Path("kimi_real_weight_results.md").write_text("\n".join(report_lines))
    print(json.dumps({
        "result_file": "kimi_real_weight_results.json",
        "matrices_tested": len(output["matrices"]),
        "results": [
            {
                "layer": m["layer"],
                "projection": m["projection"],
                "shape": m["shape"],
                "ranks": m["ranks"],
            }
            for m in output["matrices"]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
