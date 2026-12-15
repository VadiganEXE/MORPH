from __future__ import annotations

import json
import time

import torch
import torch.nn.functional as F

from morph import fit_equation_cover


def build_matrix(size=96, modulus=16, noise_fraction=0.10):
    """32 additive equation components on two different scattered supports."""
    torch.manual_seed(20261215)
    row = torch.arange(size).view(-1, 1)
    col = torch.arange(size).view(1, -1)
    family_a = torch.randn(modulus) * 2.0
    family_b = torch.randn(modulus) * 2.0
    component_a = family_a[(row + col).remainder(modulus)]
    component_b = family_b[(row + 2 * col).remainder(modulus)]
    signal = component_a + component_b
    signal_std = float(signal.std())
    noise = torch.randn_like(signal) * (signal_std * noise_fraction)
    return signal + noise, signal, signal_std


def timed(fn, repeats=50):
    for _ in range(5):
        fn()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) * 1000.0 / repeats


def run_case(name, weight, planted_equations, max_equations=48):
    start = time.perf_counter()
    operator, report = fit_equation_cover(
        weight,
        degree=0,
        moduli=(16,),
        max_equations=max_equations,
        target_residual_fraction=0.0,
        min_candidate_r2=0.10,
    )
    fit_wall_seconds = time.perf_counter() - start
    reconstructed = operator.dense_weight()
    x = torch.randn(16, weight.shape[1])
    expected = F.linear(x, weight)
    actual = operator(x)
    dense_ms = timed(lambda: F.linear(x, weight))
    direct_ms = timed(lambda: operator(x))
    return {
        "case": name,
        "shape": list(weight.shape),
        "planted_equation_components": planted_equations,
        "discovered_equations": report.equation_count,
        "candidate_count": report.candidate_count,
        "represented_fraction": report.represented_fraction,
        "residual_fraction": report.residual_fraction,
        "original_bytes": report.original_bytes,
        "represented_bytes": report.represented_bytes,
        "storage_ratio": report.storage_ratio,
        "fit_seconds": fit_wall_seconds,
        "dense_ms": dense_ms,
        "direct_equation_plus_residual_ms": direct_ms,
        "measured_speedup": dense_ms / max(direct_ms, 1e-12),
        "max_weight_error": float((reconstructed - weight).abs().max()),
        "relative_weight_error": float((reconstructed - weight).norm() / weight.norm().clamp_min(1e-12)),
        "max_output_error": float((actual - expected).abs().max()),
        "relative_output_error": float((actual - expected).norm() / expected.norm().clamp_min(1e-12)),
        "residual_is_dense": bool(operator.residual_dense.numel() != 0),
    }


def main():
    torch.set_num_threads(1)
    noisy, signal, signal_std = build_matrix(noise_fraction=0.10)
    exact, _, _ = build_matrix(noise_fraction=0.0)
    torch.manual_seed(20261216)
    random_control = torch.randn_like(noisy) * signal_std
    results = [
        run_case("32_additive_equations_exact", exact, 32),
        run_case("32_additive_equations_plus_10pct_noise", noisy, 32),
        run_case("fully_random_gaussian_control", random_control, 0),
    ]
    print(json.dumps({
        "test": "MORPH iterative additive residual stress test",
        "seed": 20261215,
        "tensor_shape": list(noisy.shape),
        "equation_families": [
            "constant value on (row + column) mod 16 == residue",
            "constant value on (row + 2*column) mod 16 == residue",
        ],
        "planted_equation_count": 32,
        "noise_fraction_of_signal_std": 0.10,
        "signal_std": signal_std,
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
