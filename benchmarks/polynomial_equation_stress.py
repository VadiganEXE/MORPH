from __future__ import annotations

import json
import time

import torch
import torch.nn.functional as F

from morph import fit_equation_cover
from morph.equations import _candidate_equations, _patterns


def build_polynomial_matrix(size=64, modulus=16, support_families=((1, 1), (1, 2))):
    torch.manual_seed(20261219)
    row = torch.linspace(-1.0, 1.0, size).view(-1, 1).expand(size, size)
    col = torch.linspace(-1.0, 1.0, size).view(1, -1).expand(size, size)
    r, c = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    weight = torch.zeros((size, size), dtype=torch.float32)
    planted = []
    for support in support_families:
        for residue in range(modulus):
            coefficients = torch.randn(3) * torch.tensor([1.5, 0.7, 0.7])
            mask = ((support[0] * r + support[1] * c) % modulus) == residue
            values = coefficients[0] + coefficients[1] * row + coefficients[2] * col
            weight[mask] += values[mask]
            planted.append((support, residue, coefficients.tolist()))
    return weight, planted


def corrupt_sparse(signal, fraction=0.10):
    torch.manual_seed(20261220)
    result = signal.clone()
    count = int(result.numel() * fraction)
    indices = torch.randperm(result.numel())[:count]
    result.view(-1)[indices] = torch.randn(count) * (float(signal.std()) * 3.0)
    return result


def run_case(name, weight, planted_count):
    start = time.perf_counter()
    operator, report = fit_equation_cover(
        weight,
        degree=1,
        moduli=(16,),
        max_equations=64,
        target_residual_fraction=0.0,
        min_candidate_r2=0.0005,
    )
    fit_seconds = time.perf_counter() - start
    reconstructed = operator.dense_weight()
    x = torch.randn(8, weight.shape[1])
    expected = F.linear(x, weight)
    actual = operator(x)
    return {
        "case": name,
        "shape": list(weight.shape),
        "planted_equations": planted_count,
        "discovered_equations": report.equation_count,
        "discovered_support_families": {
            str(key): sum(1 for m, item_support, _, _ in operator._equation_metadata if (m, item_support) == key)
            for key in sorted({(m, item_support) for m, item_support, _, _ in operator._equation_metadata})
        },
        "discovered_residues": {
            str(key): sorted({residue for m, item_support, residue, _ in operator._equation_metadata if (m, item_support) == key})
            for key in sorted({(m, item_support) for m, item_support, _, _ in operator._equation_metadata})
        },
        "represented_fraction": report.represented_fraction,
        "residual_fraction": report.residual_fraction,
        "original_bytes": report.original_bytes,
        "represented_bytes": report.represented_bytes,
        "storage_ratio": report.storage_ratio,
        "fit_seconds": fit_seconds,
        "max_weight_error": float((reconstructed - weight).abs().max()),
        "relative_weight_error": float((reconstructed - weight).norm() / weight.norm().clamp_min(1e-12)),
        "max_output_error": float((actual - expected).abs().max()),
        "relative_output_error": float((actual - expected).norm() / expected.norm().clamp_min(1e-12)),
        "residual_is_dense": bool(operator.residual_dense.numel() != 0),
    }


def candidate_diagnostics(weight):
    patterns = {16: _patterns(2, 16)}
    candidates, scored = _candidate_equations(
        weight, degree=1, moduli=(16,), patterns=patterns
    )
    grouped = {}
    for equation, _, reduction, r2, validation_count, full_reduction in candidates:
        key = str((equation.modulus, equation.support_coefficients))
        item = grouped.setdefault(key, {
            "candidate_count": 0,
            "max_validation_l1_reduction": 0.0,
            "max_full_l1_reduction": 0.0,
            "max_validation_count": 0,
        })
        item["candidate_count"] += 1
        item["max_validation_l1_reduction"] = max(item["max_validation_l1_reduction"], r2)
        item["max_full_l1_reduction"] = max(item["max_full_l1_reduction"], full_reduction)
        item["max_validation_count"] = max(item["max_validation_count"], validation_count)
    return {
        "patterns_searched": [list(pattern) for pattern in patterns[16]],
        "candidate_support_diagnostics": grouped,
        "scored_candidates": scored,
    }


def main():
    torch.set_num_threads(1)
    exact, planted = build_polynomial_matrix()
    sparse = corrupt_sparse(exact, 0.10)
    broad, broad_planted = build_polynomial_matrix(
        support_families=((1, 1), (1, 2), (1, 3), (1, 4))
    )
    broad_sparse = corrupt_sparse(broad, 0.05)
    torch.manual_seed(20261221)
    random_control = torch.randn_like(exact) * float(exact.std())
    results = [
        run_case("32_overlapping_degree1_equations_exact", exact, len(planted)),
        run_case("32_overlapping_degree1_equations_plus_10pct_sparse_outliers", sparse, len(planted)),
        run_case("64_overlapping_degree1_equations_four_support_families_exact", broad, len(broad_planted)),
        run_case("64_overlapping_degree1_equations_four_support_families_plus_5pct_outliers", broad_sparse, len(broad_planted)),
        run_case("fully_random_gaussian_control", random_control, 0),
    ]
    print(json.dumps({
        "test": "MORPH mixed polynomial equation stress test",
        "tensor_shape": list(exact.shape),
        "degree": 1,
        "equation_families": [
            "affine polynomial on (row + k*column) mod 16, k=1..4",
        ],
        "broad_signal_diagnostics": candidate_diagnostics(broad),
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
