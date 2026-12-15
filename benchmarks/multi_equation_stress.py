from __future__ import annotations

import json
import time

import torch
import torch.nn.functional as F

from morph import fit_equation_cover


def build_matrix(size=128, modulus=16):
    """32 additive scattered equations with independent random coefficients."""
    torch.manual_seed(20261215)
    row = torch.arange(size).view(-1, 1)
    col = torch.arange(size).view(1, -1)
    family_a = torch.randn(modulus) * 2.0
    family_b = torch.randn(modulus) * 2.0
    component_a = family_a[(row + col).remainder(modulus)]
    component_b = family_b[(row + 2 * col).remainder(modulus)]
    return component_a + component_b


def corrupt_sparse(signal, fraction=0.10):
    """Replace a random 10% of entries with unrelated values."""
    torch.manual_seed(20261216)
    result = signal.clone()
    count = int(result.numel() * fraction)
    indices = torch.randperm(result.numel())[:count]
    values = torch.randn(count) * (float(signal.std()) * 3.0)
    result.view(-1)[indices] = values
    return result, indices


def timed(fn, repeats=40):
    for _ in range(5):
        fn()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) * 1000.0 / repeats


def run_case(name, weight, planted_equations, max_equations=64):
    start = time.perf_counter()
    operator, report = fit_equation_cover(
        weight,
        degree=0,
        moduli=(16,),
        max_equations=max_equations,
        target_residual_fraction=0.0,
        min_candidate_r2=0.0005,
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
        "discovered_support_families": {
            str(key): sum(1 for m, item_support, _, _ in operator._equation_metadata if (m, item_support) == key)
            for key in sorted({(m, item_support) for m, item_support, _, _ in operator._equation_metadata})
        },
        "discovered_residues": {
            str(key): sorted({residue for m, item_support, residue, _ in operator._equation_metadata if (m, item_support) == key})
            for key in sorted({(m, item_support) for m, item_support, _, _ in operator._equation_metadata})
        },
        "residual_counts_by_known_support": {
            str((16, coeffs)): torch.bincount(
                ((operator._residual_coordinates()[:, 0] * coeffs[0]
                  + operator._residual_coordinates()[:, 1] * coeffs[1]) % 16),
                minlength=16,
            ).tolist()
            for coeffs in ((1, 1), (1, 2))
        },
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
    signal = build_matrix()
    sparse_corrupt_5, _ = corrupt_sparse(signal, 0.05)
    sparse_corrupt_10, _ = corrupt_sparse(signal, 0.10)
    torch.manual_seed(20261217)
    dense_noise = signal + torch.randn_like(signal) * (float(signal.std()) * 0.10)
    torch.manual_seed(20261218)
    random_control = torch.randn_like(signal) * float(signal.std())
    results = [
        run_case("32_equations_exact", signal, 32),
        run_case("32_equations_plus_5pct_sparse_random_outliers", sparse_corrupt_5, 32),
        run_case("32_equations_plus_10pct_sparse_random_outliers", sparse_corrupt_10, 32),
        run_case("32_equations_plus_10pct_dense_gaussian_noise", dense_noise, 32),
        run_case("fully_random_gaussian_control", random_control, 0),
    ]
    print(json.dumps({
        "test": "MORPH robust additive residual stress test",
        "seed": 20261215,
        "tensor_shape": list(signal.shape),
        "equation_families": [
            "random constant on (row + column) mod 16 == residue",
            "random constant on (row + 2*column) mod 16 == residue",
        ],
        "planted_equation_count": 32,
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
