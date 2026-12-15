from __future__ import annotations

import json
import time

import torch
import torch.nn.functional as F

from morph import fit_equation_cover


def build_32_equation_matrix(size=128, equation_count=32, noise_fraction=0.0):
    """32 independently valued equations over scattered modular diagonals."""
    torch.manual_seed(20261215)
    rows = torch.arange(size).view(-1, 1)
    cols = torch.arange(size).view(1, -1)
    support_id = (rows + cols) % equation_count
    equation_values = torch.randn(equation_count) * 2.0
    weight = equation_values[support_id].to(torch.float32)
    signal_std = float(weight.std())
    if noise_fraction:
        weight = weight + torch.randn_like(weight) * (signal_std * noise_fraction)
    return weight, signal_std


def timed(fn, repeats=30):
    for _ in range(5):
        fn()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) * 1000.0 / repeats


def run_case(name, weight, planted_equations, max_equations=40):
    start = time.perf_counter()
    operator, report = fit_equation_cover(
        weight,
        degree=0,
        moduli=(32,),
        max_equations=max_equations,
        target_residual_fraction=0.0,
    )
    fit_wall_seconds = time.perf_counter() - start
    reconstructed = operator.dense_weight()
    x = torch.randn(16, weight.shape[1])
    expected = F.linear(x, weight)
    actual = operator(x)
    dense_ms = timed(lambda: F.linear(x, weight))
    equation_ms = timed(lambda: operator(x))
    return {
        "case": name,
        "shape": list(weight.shape),
        "planted_equations": planted_equations,
        "discovered_equations": report.equation_count,
        "candidate_count": report.candidate_count,
        "represented_fraction": report.represented_fraction,
        "residual_fraction": report.residual_fraction,
        "original_bytes": report.original_bytes,
        "represented_bytes": report.represented_bytes,
        "storage_ratio": report.storage_ratio,
        "fit_seconds": fit_wall_seconds,
        "dense_ms": dense_ms,
        "direct_equation_plus_residual_ms": equation_ms,
        "measured_speedup": dense_ms / max(equation_ms, 1e-12),
        "max_weight_error": float((reconstructed - weight).abs().max()),
        "relative_weight_error": float((reconstructed - weight).norm() / weight.norm().clamp_min(1e-12)),
        "max_output_error": float((actual - expected).abs().max()),
        "relative_output_error": float((actual - expected).norm() / expected.norm().clamp_min(1e-12)),
        "residual_is_dense": bool(operator.residual_dense.numel() != 0),
    }


def main():
    torch.set_num_threads(1)
    exact, signal_std = build_32_equation_matrix(noise_fraction=0.0)
    noisy, _ = build_32_equation_matrix(noise_fraction=0.10)
    torch.manual_seed(20261216)
    random_control = torch.randn_like(exact) * signal_std
    results = [
        run_case("32_equations_exact_scattered_support", exact, 32),
        run_case("same_32_equations_plus_10pct_noise", noisy, 32),
        run_case("fully_random_gaussian_control", random_control, 0),
    ]
    print(json.dumps({
        "test": "MORPH 32-equation scattered-support stress test",
        "seed": 20261215,
        "tensor_shape": list(exact.shape),
        "equation_support": "(row + column) mod 32",
        "noise_fraction_of_signal_std": 0.10,
        "signal_std": signal_std,
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
