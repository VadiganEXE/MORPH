from __future__ import annotations

import json
import statistics
import time

import torch
import torch.nn.functional as F

from morph import fit_equation_cover
from morph.equations import _candidate_equations, _patterns, _support_mask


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


def latency_ms(function, value, repeats=30):
    with torch.inference_mode():
        for _ in range(5):
            function(value)
        samples = []
        for _ in range(3):
            start = time.perf_counter()
            for _ in range(repeats):
                function(value)
            samples.append((time.perf_counter() - start) * 1000.0 / repeats)
    return statistics.median(samples)


def run_case(name, weight, planted_count):
    input_before = weight.clone()
    input_std = float(weight.std())
    input_max_abs = float(weight.abs().max())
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
    latency = {}
    if report.equation_count:
        for batch_size in (1, 8, 32):
            sample = torch.randn(batch_size, weight.shape[1])
            dense_ms = latency_ms(lambda value: F.linear(value, weight), sample)
            equation_ms = latency_ms(operator, sample)
            latency[str(batch_size)] = {
                "dense_ms": dense_ms,
                "equation_ms": equation_ms,
                "speedup": dense_ms / max(equation_ms, 1e-12),
            }
    return {
        "case": name,
        "shape": list(weight.shape),
        "planted_equations": planted_count,
        "input_std": input_std,
        "input_max_abs": input_max_abs,
        "input_mutation_max": float((weight - input_before).abs().max()),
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
        "latency_ms": latency,
        "max_weight_error": float((reconstructed - weight).abs().max()),
        "residual_max_abs": float((reconstructed - weight).abs().max()),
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
    best = max(
        candidates,
        key=lambda item: item[2] / max(item[0].coefficients.numel(), 1),
        default=None,
    )
    best_diagnostic = None
    if best is not None:
        equation, dense, reduction, r2, validation_count, full_reduction = best
        support_mask = _support_mask(
            tuple(weight.shape), equation.support_coefficients,
            equation.modulus, equation.residue, device=weight.device,
        ).reshape(weight.shape)
        before_global = float(weight.abs().sum())
        after_global = float((weight - dense).abs().sum())
        before_support = float(weight[support_mask].abs().sum())
        after_support = float((weight - dense)[support_mask].abs().sum())
        best_diagnostic = {
            "support": list(equation.support_coefficients),
            "residue": equation.residue,
            "validation_r2": r2,
            "validation_count": validation_count,
            "reported_full_reduction": full_reduction,
            "global_l1_reduction_from_dense": before_global - after_global,
            "support_l1_reduction_from_dense": before_support - after_support,
        }
    return {
        "patterns_searched": [list(pattern) for pattern in patterns[16]],
        "candidate_support_diagnostics": grouped,
        "best_candidate": best_diagnostic,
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
    large, large_planted = build_polynomial_matrix(
        size=128, support_families=((1, 1), (1, 2), (1, 3), (1, 4))
    )
    large_sparse = corrupt_sparse(large, 0.05)
    torch.manual_seed(20261221)
    random_control = torch.randn_like(exact) * float(exact.std())
    results = [
        run_case("32_overlapping_degree1_equations_exact", exact, len(planted)),
        run_case("32_overlapping_degree1_equations_plus_10pct_sparse_outliers", sparse, len(planted)),
        run_case("64_overlapping_degree1_equations_four_support_families_exact", broad, len(broad_planted)),
        run_case("64_overlapping_degree1_equations_four_support_families_plus_5pct_outliers", broad_sparse, len(broad_planted)),
        run_case("128x128_64_equations_four_support_families_exact", large, len(large_planted)),
        run_case("128x128_64_equations_four_support_families_plus_5pct_outliers", large_sparse, len(large_planted)),
        run_case("fully_random_gaussian_control", random_control, 0),
    ]
    print(json.dumps({
        "test": "MORPH mixed polynomial equation stress test",
        "tensor_shape": list(exact.shape),
        "degree": 1,
        "equation_families": [
            "affine polynomial on (row + k*column) mod 16, k=1..4",
        ],
        "corruption_diagnostics": {
            "broad_corruption_count": int(torch.count_nonzero(broad_sparse - broad)),
            "broad_corruption_max": float((broad_sparse - broad).abs().max()),
            "large_corruption_count": int(torch.count_nonzero(large_sparse - large)),
            "large_corruption_max": float((large_sparse - large).abs().max()),
        },
        "broad_signal_diagnostics": candidate_diagnostics(broad),
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
