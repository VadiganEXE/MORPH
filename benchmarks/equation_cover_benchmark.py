from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F

from morph import fit_equation_cover


def timed(fn, repeats: int) -> float:
    for _ in range(2):
        fn()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) * 1000.0 / repeats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--out", type=int)
    parser.add_argument("--in-y", type=int)
    parser.add_argument("--in-z", type=int)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    out = args.out or args.size
    in_y = args.in_y or args.size
    in_z = args.in_z or args.size
    i, j, k = torch.meshgrid(
        torch.arange(out), torch.arange(in_y), torch.arange(in_z), indexing="ij"
    )
    weight = torch.where((i + j + k) % 2 == 0, 3.0, 5.0).float()
    operator, report = fit_equation_cover(
        weight, degree=0, moduli=(2,), max_equations=4,
        target_residual_fraction=0.0,
    )
    x = torch.randn(1, in_y * in_z)
    dense = weight.reshape(out, in_y * in_z)
    dense_ms = timed(lambda: F.linear(x, dense), args.repeats)
    equation_ms = timed(lambda: operator(x), args.repeats)
    expected = F.linear(x, dense)
    actual = operator(x)
    relative_error = float((actual - expected).norm() / expected.norm().clamp_min(1e-12))
    dense_macs = out * in_y * in_z
    equation_macs = (in_y * in_z) + report.equation_count * out
    result = {
        "shape": list(weight.shape),
        "equations": report.equation_count,
        "residual_values": report.residual_values,
        "residual_fraction": report.residual_fraction,
        "equation_parameters": report.equation_parameters,
        "original_values": report.original_values,
        "original_bytes": report.original_bytes,
        "runtime_buffer_bytes": report.runtime_buffer_bytes,
        "equation_metadata_bytes": report.equation_metadata_bytes,
        "represented_bytes": report.represented_bytes,
        "storage_ratio": report.storage_ratio,
        "dense_ms": dense_ms,
        "equation_ms": equation_ms,
        "latency_ratio_dense_over_equation": dense_ms / max(equation_ms, 1e-12),
        "estimated_dense_macs": dense_macs,
        "estimated_equation_macs": equation_macs,
        "estimated_compute_reduction": dense_macs / max(equation_macs, 1),
        "exact_weight_reconstruction": bool(torch.equal(operator.dense_weight(), weight)),
        "max_output_error": float((actual - expected).abs().max()),
        "relative_output_error": relative_error,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
