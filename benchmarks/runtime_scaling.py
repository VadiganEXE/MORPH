from __future__ import annotations

import json
import statistics
import time

import torch
import torch.nn.functional as F

from morph import fit_equation_cover


def timed(fn, device: torch.device, repeats: int = 101) -> float:
    for _ in range(15):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    samples = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter_ns()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)


def make_structured(out_features: int, in_features: int, modulus: int = 2) -> torch.Tensor:
    row = torch.arange(out_features).view(-1, 1)
    col = torch.arange(in_features).view(1, -1)
    values = torch.tensor([1.25, -0.75], dtype=torch.float32)
    return values[(row + col).remainder(modulus)]


def run_case(device: torch.device, dtype: torch.dtype, out_features: int, in_features: int) -> dict:
    weight = make_structured(out_features, in_features).to(device=device, dtype=dtype)
    operator, report = fit_equation_cover(
        weight, degree=0, moduli=(2,), max_equations=2,
        target_residual_fraction=0.0,
    )
    dense_weight = weight.contiguous()
    results = []
    for batch in (1, 4, 16, 32, 64, 128):
        x = torch.randn(batch, in_features, device=device, dtype=dtype)
        expected = F.linear(x, dense_weight)
        actual = operator(x)
        error = float((actual.float() - expected.float()).norm() /
                      expected.float().norm().clamp_min(1e-12))
        dense_ms = timed(lambda: F.linear(x, dense_weight), device)
        equation_ms = timed(lambda: operator(x), device)
        results.append({
            "batch": batch,
            "dense_ms": dense_ms,
            "equation_ms": equation_ms,
            "speedup": dense_ms / max(equation_ms, 1e-12),
            "relative_output_error": error,
        })
    return {
        "device": str(device),
        "dtype": str(dtype),
        "shape": [out_features, in_features],
        "equation_count": report.equation_count,
        "represented_fraction": report.represented_fraction,
        "residual_fraction": report.residual_fraction,
        "original_bytes": report.original_bytes,
        "represented_bytes": report.represented_bytes,
        "storage_ratio": report.storage_ratio,
        "results": results,
    }


def main() -> None:
    torch.set_num_threads(1)
    out_features, in_features = 1024, 1024
    cases = [run_case(torch.device("cpu"), torch.float32, out_features, in_features)]
    if torch.cuda.is_available():
        cases.append(run_case(torch.device("cuda"), torch.float16, out_features, in_features))
    torch.manual_seed(20261215)
    random_weight = torch.randn(out_features, in_features)
    random_operator, random_report = fit_equation_cover(
        random_weight, degree=0, moduli=(2,), max_equations=2,
        target_residual_fraction=0.0,
    )
    cases.append({
        "device": "cpu",
        "dtype": "torch.float32",
        "case": "random_control",
        "equation_count": random_report.equation_count,
        "represented_fraction": random_report.represented_fraction,
        "residual_fraction": random_report.residual_fraction,
        "storage_ratio": random_report.storage_ratio,
        "exact_reconstruction": bool(torch.equal(random_operator.dense_weight(), random_weight)),
    })
    print(json.dumps({
        "benchmark": "MORPH direct evaluator batch scaling",
        "method": "median single-call latency after warmup; synchronization included on CUDA",
        "cases": cases,
    }, indent=2))


if __name__ == "__main__":
    main()
