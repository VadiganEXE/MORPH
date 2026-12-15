from __future__ import annotations

import json
import random
import time

import torch

from morph.equations import (
    Equation,
    _equation_dense,
    _patterns,
    _powers,
    fit_equation_cover,
)


def build_planted_tensor(shape=(16, 16, 16), planted_count=32, noise_fraction=0.05):
    """Sum 32 scattered modular-polynomial components, then contaminate them."""
    random.seed(20261215)
    torch.manual_seed(20261215)
    ndim = len(shape)
    moduli = (2, 3, 5)
    degree = 1
    powers = _powers(ndim, degree)
    supports = []
    for modulus in moduli:
        for coefficients in _patterns(ndim, modulus):
            for residue in range(modulus):
                supports.append((modulus, coefficients, residue))
    random.shuffle(supports)

    weight = torch.zeros(shape, dtype=torch.float32)
    used = supports[:planted_count]
    for index, (modulus, support_coefficients, residue) in enumerate(used):
        coefficients = torch.randn(len(powers), dtype=torch.float64) * (0.15 + (index % 5) * 0.07)
        equation = Equation(
            modulus=modulus,
            support_coefficients=support_coefficients,
            residue=residue,
            powers=powers,
            coefficients=coefficients.float(),
        )
        component = _equation_dense(
            shape, modulus, support_coefficients, residue,
            powers, equation.coefficients,
            device=torch.device("cpu"), dtype=torch.float32,
        )
        weight += component

    signal_std = float(weight.std())
    noise = torch.randn_like(weight) * (signal_std * noise_fraction)
    weight += noise
    return weight, len(used), signal_std


def run_case(name, weight, max_equations=32):
    start = time.perf_counter()
    operator, report = fit_equation_cover(
        weight,
        degree=1,
        moduli=(2, 3, 5),
        max_equations=max_equations,
        target_residual_fraction=0.0,
    )
    fit_wall_seconds = time.perf_counter() - start
    reconstructed = operator.dense_weight()
    x = torch.randn(8, weight.shape[1] * weight.shape[2])
    expected = torch.nn.functional.linear(x, weight.reshape(weight.shape[0], -1))
    actual = operator(x)
    return {
        "case": name,
        "shape": list(weight.shape),
        "planted_equations": 32 if name == "32_equation_mixture_plus_noise" else 0,
        "discovered_equations": report.equation_count,
        "candidate_count": report.candidate_count,
        "represented_fraction": report.represented_fraction,
        "residual_fraction": report.residual_fraction,
        "original_bytes": report.original_bytes,
        "represented_bytes": report.represented_bytes,
        "storage_ratio": report.storage_ratio,
        "fit_seconds_reported": report.fit_seconds,
        "fit_wall_seconds": fit_wall_seconds,
        "max_weight_error": float((reconstructed - weight).abs().max()),
        "relative_weight_error": float((reconstructed - weight).norm() / weight.norm().clamp_min(1e-12)),
        "max_output_error": float((actual - expected).abs().max()),
        "relative_output_error": float((actual - expected).norm() / expected.norm().clamp_min(1e-12)),
        "residual_is_dense": bool(operator.residual_dense.numel() != 0),
    }


def main():
    torch.set_num_threads(1)
    mixed, planted, signal_std = build_planted_tensor()
    torch.manual_seed(20261216)
    random_control = torch.randn_like(mixed) * signal_std
    results = [
        run_case("32_equation_mixture_plus_noise", mixed),
        run_case("fully_random_gaussian_control", random_control),
    ]
    print(json.dumps({
        "test": "MORPH multi-equation noisy stress test",
        "seed": 20261215,
        "tensor_shape": list(mixed.shape),
        "planted_equation_count": planted,
        "noise_std_fraction_of_signal_std": 0.05,
        "signal_std": signal_std,
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
