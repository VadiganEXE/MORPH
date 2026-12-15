"""Stress-test MORPH on transformer-shaped synthetic weight blocks.

Each logical block contains six 2048x2048 FP32 matrices (96 MiB total,
about 100 MB decimal). Each matrix is reshaped to [2048, 32, 64], so
EquationCubeLinear computes the same linear map as F.linear(x, W).

The ten distributions are deliberately heterogeneous. They are synthetic
controls inspired by observed transformer-weight statistics/structures, not
claims to reproduce any particular checkpoint. Real-checkpoint validation is
still required.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

from morph import decompose_equation_cube


OUT = 2048
IN_Y = 32
IN_W = 64
MATRICES_PER_BLOCK = 6
BLOCK_NAMES = [
    "gaussian",
    "truncated_gaussian",
    "heavy_tailed",
    "outlier_mixture",
    "low_rank_plus_noise",
    "separable_polynomial",
    "separable_plus_noise",
    "axis_correlated",
    "block_structured",
    "sparse_mixture",
]


def _generator(seed: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return g


def _normal(shape: tuple[int, ...], g: torch.Generator) -> torch.Tensor:
    return torch.randn(shape, generator=g, dtype=torch.float32)


def make_weight(kind: str, seed: int) -> torch.Tensor:
    """Return one synthetic [2048, 32, 64] view of a 2048x2048 matrix."""
    g = _generator(seed)
    shape = (OUT, IN_Y, IN_W)

    if kind == "gaussian":
        w = _normal(shape, g) * 0.02
    elif kind == "truncated_gaussian":
        w = _normal(shape, g).clamp(-2.5, 2.5) * 0.02
    elif kind == "heavy_tailed":
        numerator = _normal(shape, g)
        chi = torch.randn((3, *shape), generator=g).square().sum(dim=0)
        w = numerator / torch.sqrt((chi / 3).clamp_min(1e-5)) * 0.008
        w = w.clamp(-0.25, 0.25)
    elif kind == "outlier_mixture":
        w = _normal(shape, g) * 0.018
        mask = torch.rand(shape, generator=g) < 0.002
        outliers = _normal(shape, g) * 0.16
        w = torch.where(mask, outliers, w)
    elif kind == "low_rank_plus_noise":
        rank = 8
        left = _normal((OUT, rank), g)
        right = _normal((rank, IN_Y * IN_W), g)
        low_rank = (left @ right).reshape(shape) / math.sqrt(rank)
        noise = _normal(shape, g) * 0.003
        w = low_rank * 0.02 + noise
    elif kind in ("separable_polynomial", "separable_plus_noise"):
        xo = torch.linspace(-1, 1, OUT)
        yy = torch.linspace(-1, 1, IN_Y)
        zz = torch.linspace(-1, 1, IN_W)
        a = 1 + 0.25 * xo + 0.10 * xo.square() - 0.04 * xo.pow(3)
        b = 1 - 0.30 * yy + 0.12 * yy.square()
        c = 1 + 0.20 * zz + 0.08 * zz.square() + 0.03 * zz.pow(3)
        w = (a[:, None, None] * b[None, :, None] * c[None, None, :]) * 0.02
        if kind == "separable_plus_noise":
            w = w + _normal(shape, g) * 0.0004
    elif kind == "axis_correlated":
        a = torch.cumsum(_normal((OUT,), g), dim=0)
        b = torch.cumsum(_normal((IN_Y,), g), dim=0)
        c = torch.cumsum(_normal((IN_W,), g), dim=0)
        a = (a - a.mean()) / a.std().clamp_min(1e-6)
        b = (b - b.mean()) / b.std().clamp_min(1e-6)
        c = (c - c.mean()) / c.std().clamp_min(1e-6)
        w = a[:, None, None] * b[None, :, None] * c[None, None, :] * 0.001
        w = w + _normal(shape, g) * 0.004
    elif kind == "block_structured":
        # Piecewise-constant channel groups with independent local noise.
        ob = _normal((OUT // 32, 1, 1), g)
        yb = _normal((1, IN_Y // 4, 1), g)
        zb = _normal((1, 1, IN_W // 8), g)
        coarse = (ob + yb + zb).repeat_interleave(32, 0)
        coarse = coarse.repeat_interleave(4, 1).repeat_interleave(8, 2)
        w = coarse * 0.008 + _normal(shape, g) * 0.002
    elif kind == "sparse_mixture":
        keep = torch.rand(shape, generator=g) < 0.30
        w = torch.where(keep, _normal(shape, g) * 0.035, torch.zeros(shape))
    else:
        raise ValueError(f"unknown distribution: {kind}")

    # Match RMS across cases so error and latency comparisons are meaningful.
    rms = w.square().mean().sqrt().clamp_min(1e-12)
    return (w * (0.02 / rms)).contiguous()


def timed(fn, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) * 1000.0 / repeats


def relative_error(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return float(
        (actual - reference).norm()
        / reference.norm().clamp_min(1e-30)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--matrices-per-block", type=int, default=MATRICES_PER_BLOCK)
    parser.add_argument("--degrees", nargs="+", type=int, default=[2])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--report", type=str, default="")
    args = parser.parse_args()

    if args.blocks != 10:
        if args.blocks < 1:
            raise SystemExit("--blocks must be positive")
    if args.matrices_per_block < 1 or args.batch < 1 or args.repeats < 1 or args.threads < 1:
        raise SystemExit("matrices, batch, repeats, and threads must be positive")
    if any(d < 0 for d in args.degrees):
        raise SystemExit("degrees must be non-negative")

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    x = torch.randn(args.batch, IN_Y, IN_W, dtype=torch.float32)
    x_flat = x.reshape(args.batch, IN_Y * IN_W)

    bytes_per_matrix = OUT * IN_Y * IN_W * 4
    bytes_per_block = bytes_per_matrix * args.matrices_per_block
    total_logical_bytes = 0
    summaries: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "matrices": 0,
            "dense_ms": 0.0,
            "equation_ms": 0.0,
            "equation_weight_error": 0.0,
            "equation_output_error": 0.0,
            "representation_bytes": 0.0,
            "original_bytes": 0.0,
            "residual_l2_fraction": 0.0,
        }
    )
    rows: list[dict[str, object]] = []

    for block_index in range(args.blocks):
        kind = BLOCK_NAMES[block_index % len(BLOCK_NAMES)]
        # Allocate the full logical ~100 MB block, then process its matrices
        # individually so peak temporary memory stays bounded.
        block = torch.stack([
            make_weight(kind, args.seed + block_index * 1009 + matrix_index)
            for matrix_index in range(args.matrices_per_block)
        ])
        actual_block_bytes = block.numel() * block.element_size()
        total_logical_bytes += actual_block_bytes
        block_rows = []

        for matrix_index in range(args.matrices_per_block):
            weight = block[matrix_index].contiguous()
            cube = weight.reshape(OUT, IN_Y, IN_W)
            weight_matrix = weight.reshape(OUT, IN_Y * IN_W)
            dense_fn = lambda: F.linear(x_flat, weight_matrix)
            dense_ms = timed(dense_fn, warmup=2, repeats=args.repeats)
            reference = dense_fn()

            for degree in args.degrees:
                layer, report = decompose_equation_cube(
                    cube,
                    degree_x=degree,
                    degree_y=degree,
                    degree_w=degree,
                )
                equation_fn = lambda: layer(x)
                equation_ms = timed(equation_fn, warmup=2, repeats=args.repeats)
                output = equation_fn()
                residual = cube - layer.dense_cube()
                residual_l2 = float(
                    residual.norm() / cube.norm().clamp_min(1e-30)
                )
                out_error = relative_error(output, reference)

                # Best-case sparse-residual storage estimate. A packed uint32
                # linear index plus FP16 value costs 6 bytes/nonzero. This is
                # a storage estimate, not an implemented serialization format.
                residual_rows = []
                if degree == args.degrees[-1]:
                    flat = residual.abs().flatten()
                    for fraction in (0.01, 0.05, 0.10, 0.20):
                        k = max(1, int(flat.numel() * fraction))
                        threshold = torch.kthvalue(flat, flat.numel() - k + 1).values
                        retained_mask = flat >= threshold
                        retained = int(retained_mask.sum())
                        tail = flat.masked_fill(retained_mask, 0)
                        tail_l2 = float(
                            tail.norm() / cube.norm().clamp_min(1e-30)
                        )
                        sparse_bytes = retained * 6
                        residual_rows.append({
                            "top_fraction": fraction,
                            "retained_values": retained,
                            "packed_fp16_residual_bytes_estimate": sparse_bytes,
                            "residual_error_after_retaining_top_values": tail_l2,
                        })

                # Report coefficients/bases in FP32, matching current execution.
                representation_bytes = report.representation_parameters * 4
                original_bytes = weight.numel() * weight.element_size()
                row = {
                    "block": block_index + 1,
                    "distribution": kind,
                    "matrix": matrix_index + 1,
                    "shape": [OUT, IN_Y * IN_W],
                    "degree": degree,
                    "batch": args.batch,
                    "dense_ms": dense_ms,
                    "equation_ms": equation_ms,
                    "speedup": dense_ms / max(equation_ms, 1e-12),
                    "relative_weight_error": report.relative_frobenius_error,
                    "relative_output_error": out_error,
                    "residual_l2_fraction": residual_l2,
                    "equation_representation_bytes_fp32": representation_bytes,
                    "original_weight_bytes_fp32": original_bytes,
                    "equation_only_storage_ratio": original_bytes / max(representation_bytes, 1),
                    "residual_topk": residual_rows,
                    "fit_seconds": report.decomposition_seconds,
                }
                rows.append(row)
                block_rows.append(row)

                summary = summaries[kind]
                summary["matrices"] += 1
                summary["dense_ms"] += dense_ms
                summary["equation_ms"] += equation_ms
                summary["equation_weight_error"] += report.relative_frobenius_error
                summary["equation_output_error"] += out_error
                summary["representation_bytes"] += representation_bytes
                summary["original_bytes"] += original_bytes
                summary["residual_l2_fraction"] += residual_l2

        print(json.dumps({
            "event": "block_complete",
            "block": block_index + 1,
            "distribution": kind,
            "matrices": args.matrices_per_block,
            "block_bytes": actual_block_bytes,
            "block_mib": actual_block_bytes / (1024 ** 2),
            "mean_equation_speedup": sum(float(r["speedup"]) for r in block_rows) / max(len(block_rows), 1),
            "mean_output_error": sum(float(r["relative_output_error"]) for r in block_rows) / max(len(block_rows), 1),
        }), flush=True)
        del block

    summary_rows = {}
    for kind, values in summaries.items():
        count = max(int(values["matrices"]), 1)
        summary_rows[kind] = {
            "matrices": int(values["matrices"]),
            "mean_dense_ms": values["dense_ms"] / count,
            "mean_equation_ms": values["equation_ms"] / count,
            "mean_speedup": values["dense_ms"] / max(values["equation_ms"], 1e-12),
            "mean_weight_error": values["equation_weight_error"] / count,
            "mean_output_error": values["equation_output_error"] / count,
            "mean_residual_l2_fraction": values["residual_l2_fraction"] / count,
            "equation_representation_bytes_fp32": int(values["representation_bytes"]),
            "original_weight_bytes_fp32": int(values["original_bytes"]),
            "aggregate_equation_only_storage_ratio": values["original_bytes"] / max(values["representation_bytes"], 1),
        }

    result = {
        "experiment": "MORPH transformer-shaped 1GB synthetic weight-block stress test",
        "synthetic_only": True,
        "shape_per_matrix": [OUT, IN_Y * IN_W],
        "cube_view_per_matrix": [OUT, IN_Y, IN_W],
        "matrices_per_block": args.matrices_per_block,
        "blocks": args.blocks,
        "degrees": args.degrees,
        "batch": args.batch,
        "dtype": "float32",
        "bytes_per_matrix": bytes_per_matrix,
        "bytes_per_block": bytes_per_block,
        "total_generated_bytes": total_logical_bytes,
        "total_generated_gib": total_logical_bytes / (1024 ** 3),
        "per_distribution": summary_rows,
        "matrix_results": rows,
    }
    encoded = json.dumps(result, indent=2)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as handle:
            handle.write(encoded + "\n")
    print(json.dumps({
        "event": "final_summary",
        "blocks": args.blocks,
        "matrices": args.blocks * args.matrices_per_block * len(args.degrees),
        "total_generated_bytes": total_logical_bytes,
        "total_generated_gib": total_logical_bytes / (1024 ** 3),
        "per_distribution": summary_rows,
        "report": args.report or None,
    }), flush=True)


if __name__ == "__main__":
    main()
