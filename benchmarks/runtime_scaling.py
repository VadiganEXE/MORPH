from __future__ import annotations

import json
import statistics
import time

import torch
import torch.nn.functional as F

from morph import fit_equation_cover
from morph.equations import Equation, EquationCoverLinear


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


def make_four_family_matrix(size: int) -> torch.Tensor:
    torch.manual_seed(20261219)
    row = torch.linspace(-1.0, 1.0, size).view(-1, 1).expand(size, size)
    col = torch.linspace(-1.0, 1.0, size).view(1, -1).expand(size, size)
    r, c = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    weight = torch.zeros((size, size), dtype=torch.float32)
    for support in ((1, 1), (1, 2), (1, 3), (1, 4)):
        for residue in range(16):
            coefficients = torch.randn(3) * torch.tensor([1.5, 0.7, 0.7])
            mask = ((support[0] * r + support[1] * c) % 16) == residue
            values = coefficients[0] + coefficients[1] * row + coefficients[2] * col
            weight[mask] += values[mask]
    return weight


def run_four_family_scale(device: torch.device) -> list[dict]:
    calibration = make_four_family_matrix(128)
    fitted, report = fit_equation_cover(
        calibration,
        degree=1,
        moduli=(16,),
        max_equations=64,
        target_residual_fraction=0.0,
        min_candidate_r2=0.0005,
    )
    equations = [
        Equation(modulus, support, residue, powers, fitted.coefficient_values[index].detach().cpu().clone())
        for index, (modulus, support, residue, powers) in enumerate(fitted._equation_metadata)
    ]
    results = []
    for size in (1024, 2048):
        weight = make_four_family_matrix(size).to(device=device)
        operator = EquationCoverLinear(
            (size, size),
            equations,
            torch.empty((0, 2), dtype=torch.long),
            torch.empty((0,), dtype=weight.dtype),
            dtype=weight.dtype,
        ).to(device=device)
        reconstructed = operator.dense_weight()
        relative_weight_error = float(
            (reconstructed - weight).norm() / weight.norm().clamp_min(1e-12)
        )
        runtime_buffer_bytes = sum(
            buffer.numel() * buffer.element_size() for buffer in operator.buffers()
        )
        unique_families = {
            (item[0], item[1]) for item in operator._equation_metadata
        }
        powers = operator._equation_metadata[0][3]
        metadata_bytes = (
            sum(8 * (1 + len(support)) for _, support in unique_families)
            + 8 * len(operator._equation_metadata)
            + 8 * (len(powers) + sum(len(power) for power in powers))
        )
        original_bytes = weight.numel() * weight.element_size()
        represented_bytes = runtime_buffer_bytes + metadata_bytes
        timings = []
        for batch in (1, 4, 16, 32, 64):
            x = torch.randn(batch, size, device=device, dtype=weight.dtype)
            expected = F.linear(x, weight)
            actual = operator(x)
            error = float(
                (actual.float() - expected.float()).norm()
                / expected.float().norm().clamp_min(1e-12)
            )
            dense_ms = timed(lambda: F.linear(x, weight), device, repeats=31)
            equation_ms = timed(lambda: operator(x), device, repeats=31)
            timings.append({
                "batch": batch,
                "dense_ms": dense_ms,
                "equation_ms": equation_ms,
                "speedup": dense_ms / max(equation_ms, 1e-12),
                "relative_output_error": error,
            })
        results.append({
            "device": str(device),
            "shape": [size, size],
            "planted_equations": 64,
            "fitted_equations_on_128_calibration": report.equation_count,
            "residual_fraction_on_calibration": report.residual_fraction,
            "original_bytes": original_bytes,
            "runtime_buffer_bytes": runtime_buffer_bytes,
            "metadata_bytes": metadata_bytes,
            "represented_bytes": represented_bytes,
            "storage_ratio": original_bytes / max(represented_bytes, 1),
            "relative_weight_error": relative_weight_error,
            "results": timings,
        })
    return results


def main() -> None:
    torch.set_num_threads(1)
    out_features, in_features = 1024, 1024
    cases = [run_case(torch.device("cpu"), torch.float32, out_features, in_features)]
    multi_family_cases = run_four_family_scale(torch.device("cpu"))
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
        "64_equation_four_family_scaling": multi_family_cases,
    }, indent=2))


if __name__ == "__main__":
    main()
