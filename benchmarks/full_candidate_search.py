"""Full-size 421-candidate search on synthetic MoE projection-shaped matrices.

Runs the complete candidate bank once per residual for gate/up/down-shaped
matrices. The dense residual remains in the timed path; no equation-only
speedup is reported as a complete speedup.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from morph.sequential import decompose_sequential


def make_weight(kind: str, rows: int, cols: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "random":
        value = torch.randn(rows, cols, generator=g, dtype=torch.float32)
    else:
        r = torch.linspace(-1.0, 1.0, rows).unsqueeze(1)
        c = torch.linspace(-1.0, 1.0, cols).unsqueeze(0)
        smooth = (
            0.7 * torch.sin(2.1 * r) * torch.cos(1.7 * c)
            + 0.2 * r * c
            + 0.1 * (r.square() + c.square())
        )
        if kind == "structured":
            value = smooth
        elif kind == "mixed":
            noise = torch.randn(rows, cols, generator=g, dtype=torch.float32)
            value = 0.5 * smooth + 0.5 * noise
        else:
            raise ValueError(kind)
    return value.to(torch.float16).contiguous()


def median_ms(fn, warmup: int, repeats: int) -> float:
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        values = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            fn()
            values.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(values)


def tensor_bytes(module: torch.nn.Module) -> int:
    seen: set[tuple[int, int]] = set()
    total = 0
    for value in list(module.parameters()) + list(module.buffers()):
        if value is None:
            continue
        storage = value.untyped_storage()
        key = (storage.data_ptr(), storage.nbytes())
        if key not in seen:
            seen.add(key)
            total += storage.nbytes()
    return total


def run_case(kind: str, rows: int, cols: int, seed: int, repeats: int) -> dict:
    weight = make_weight(kind, rows, cols, seed)
    torch.manual_seed(seed + 1000)
    x = torch.randn(1, cols, dtype=torch.float16)
    started = time.perf_counter()
    model, report = decompose_sequential(
        weight,
        max_stages=1,
        max_degree=4,
        max_kron_terms=4,
        min_relative_improvement=0.0,
        target_relative_error=0.0,
        keep_dense_residual=True,
    )
    fit_wall_seconds = time.perf_counter() - started
    model.eval()

    dense = lambda: F.linear(x, weight)
    complete = lambda: model(x)
    reference = dense()
    actual = complete()
    rel_error = float(
        torch.linalg.vector_norm(actual.float() - reference.float())
        / torch.linalg.vector_norm(reference.float()).clamp_min(1e-30)
    )
    dense_ms = median_ms(dense, 5, repeats)
    complete_ms = median_ms(complete, 5, repeats)
    original_bytes = weight.numel() * weight.element_size()
    represented_bytes = tensor_bytes(model)
    stage = report.stages[0] if report.stages else None
    return {
        "distribution": kind,
        "shape": [rows, cols],
        "dtype": "float16",
        "candidate_bank": {
            "generated": report.candidates_generated,
            "evaluated": report.candidates_evaluated,
            "rejected_by_size_or_score": report.candidates_rejected,
            "fit_failures": report.candidate_fit_failures,
        },
        "selected": None if stage is None else {
            "method": stage.method,
            "parameters": stage.parameters,
            "relative_residual_before": stage.relative_residual_before,
            "relative_residual_after": stage.relative_residual_after,
        },
        "fit_seconds_reported": report.fit_seconds,
        "fit_wall_seconds": fit_wall_seconds,
        "equation_parameters": report.equation_parameters,
        "residual_parameters": report.residual_parameters,
        "relative_reconstruction_error": report.relative_reconstruction_error,
        "original_bytes": original_bytes,
        "represented_bytes": represented_bytes,
        "storage_ratio": represented_bytes / original_bytes,
        "dense_fp16_ms": dense_ms,
        "complete_equations_plus_residual_ms": complete_ms,
        "complete_speedup": dense_ms / complete_ms,
        "relative_output_error_vs_dense_fp16": rel_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--report", default="morph-full-candidate-search.json")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cases = []
    for rows, cols, label in ((512, 2048, "gate_up"), (2048, 512, "down")):
        for offset, kind in enumerate(("random", "structured", "mixed")):
            print(f"START {label} {kind} [{rows}, {cols}]", flush=True)
            case = run_case(kind, rows, cols, 20261215 + offset, args.repeats)
            case["projection_shape"] = label
            cases.append(case)
            print(json.dumps(case, sort_keys=True), flush=True)
    result = {
        "experiment": "full 421-candidate sequential search",
        "synthetic_only": True,
        "search_rounds": 1,
        "max_degree": 4,
        "max_kron_terms": 4,
        "cases": cases,
    }
    Path(args.report).write_text(json.dumps(result, indent=2))
    print("FINAL " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
