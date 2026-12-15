"""End-to-end latency and storage benchmark for sequential equation fitting.

Reports dense FP32/FP64 baselines, equation-only execution, and the complete
sequential representation including its dense residual. Timing is inference-only;
fit time is reported separately. Run with PYTHONPATH=src.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from morph import decompose_sequential


def make_weight(size: int, kind: str, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    # Kronecker factor dimensions multiply to the requested square matrix:
    # (size/8 x size/8) kron (8 x 8) -> (size x size).
    factor_a = (size // 8, size // 8)
    factor_b = (8, 8)
    a1 = torch.randn(*factor_a, generator=generator)
    b1 = torch.randn(*factor_b, generator=generator)
    a2 = torch.randn(*factor_a, generator=generator)
    b2 = torch.randn(*factor_b, generator=generator)
    structured = torch.kron(a1, b1) + torch.kron(a2, b2)
    if kind == "structured":
        return structured
    if kind == "noisy":
        noise = torch.randn(size, size, generator=generator)
        return structured + noise * (structured.std() * 0.01)
    if kind == "random":
        return torch.randn(size, size, generator=generator)
    raise ValueError(f"unknown weight kind: {kind}")


def tensor_payload_bytes(module: torch.nn.Module) -> int:
    # Exact tensor payload bytes in state_dict; excludes file/container metadata.
    return sum(t.numel() * t.element_size() for t in module.state_dict().values())


def median_latency_ms(fn, *, warmup: int, repeats: int) -> float:
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        samples = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            fn()
            samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)


def equation_only(model, x: torch.Tensor) -> torch.Tensor:
    work = x.to(torch.float64)
    result = torch.zeros((*x.shape[:-1], model.out_features),
                         dtype=torch.float64, device=x.device)
    for stage in model.stages:
        result = result + stage(work)
    return result.to(dtype=x.dtype)


def run_case(size: int, kind: str, batches: list[int], repeats: int,
             warmup: int, seed: int) -> dict:
    weight = make_weight(size, kind, seed).contiguous()
    model, report = decompose_sequential(
        weight,
        max_stages=2,
        max_degree=0,
        max_kron_terms=1,
        min_relative_improvement=1e-8,
        keep_dense_residual=True,
    )
    payload_bytes = tensor_payload_bytes(model)
    dense_bytes = weight.numel() * weight.element_size()
    stage_bytes = sum(
        t.numel() * t.element_size()
        for stage in model.stages
        for t in list(stage.parameters()) + list(stage.buffers())
    )
    residual_bytes = model.residual.numel() * model.residual.element_size()
    result = {
        "size": size,
        "kind": kind,
        "dtype": str(weight.dtype),
        "stages": [
            {
                "index": stage.index,
                "method": stage.method,
                "parameters": stage.parameters,
                "relative_residual_before": stage.relative_residual_before,
                "relative_residual_after": stage.relative_residual_after,
                "fit_seconds": stage.fit_seconds,
            }
            for stage in report.stages
        ],
        "fit_seconds_total": report.fit_seconds,
        "relative_weight_reconstruction_error": report.relative_reconstruction_error,
        "dense_weight_bytes": dense_bytes,
        "equation_tensor_bytes": stage_bytes,
        "residual_tensor_bytes": residual_bytes,
        "complete_state_tensor_bytes": payload_bytes,
        "storage_ratio_dense_over_complete": dense_bytes / max(payload_bytes, 1),
        "batches": [],
    }

    for batch in batches:
        x = torch.randn(batch, size)
        dense32 = lambda: F.linear(x, weight)
        dense64 = lambda: F.linear(x.double(), weight.double()).float()
        eq_only = lambda: equation_only(model, x)
        complete = lambda: model(x)
        reference = dense32()
        equation_output = eq_only()
        complete_output = complete()
        denom = torch.linalg.vector_norm(reference).clamp_min(1e-30)
        eq_error = float(torch.linalg.vector_norm(equation_output - reference) / denom)
        complete_error = float(torch.linalg.vector_norm(complete_output - reference) / denom)
        row = {
            "batch": batch,
            "dense_fp32_ms": median_latency_ms(dense32, warmup=warmup, repeats=repeats),
            "dense_fp64_ms": median_latency_ms(dense64, warmup=warmup, repeats=repeats),
            "equations_only_ms": median_latency_ms(eq_only, warmup=warmup, repeats=repeats),
            "complete_sequential_ms": median_latency_ms(complete, warmup=warmup, repeats=repeats),
            "equations_only_relative_output_error": eq_error,
            "complete_relative_output_error": complete_error,
        }
        row["complete_speedup_vs_dense_fp32"] = (
            row["dense_fp32_ms"] / max(row["complete_sequential_ms"], 1e-12)
        )
        row["equations_only_speedup_vs_dense_fp32"] = (
            row["dense_fp32_ms"] / max(row["equations_only_ms"], 1e-12)
        )
        result["batches"].append(row)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[64, 128])
    parser.add_argument("--kinds", nargs="+", choices=["structured", "noisy", "random"],
                        default=["structured", "noisy", "random"])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 16, 32])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--report", type=Path, default=Path("morph-sequential-benchmark.json"))
    args = parser.parse_args()
    if min(args.sizes) < 8 or min(args.batches) < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("sizes must be >=8, batches/repeats positive, warmup non-negative")
    torch.set_num_threads(args.threads)
    results = []
    for size in args.sizes:
        if size % 8:
            parser.error("all sizes must be divisible by 8")
        for index, kind in enumerate(args.kinds):
            item = run_case(size, kind, args.batches, args.repeats,
                            args.warmup, args.seed + size * 10 + index)
            results.append(item)
            print(json.dumps(item, sort_keys=True), flush=True)
    args.report.write_text(json.dumps({
        "benchmark": "sequential-equation-end-to-end",
        "torch_version": torch.__version__,
        "device": "cpu",
        "threads": args.threads,
        "results": results,
    }, indent=2))
    print(f"wrote {args.report}", flush=True)


if __name__ == "__main__":
    main()
