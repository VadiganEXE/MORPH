"""Sweep 3-D equation block sizes, polynomial degrees, and sparse residual budgets.

Reports fit time, stored values, weight/output error, and actual direct-forward
latency against dense contraction. Run on the target device; CPU results are not
a proxy for CUDA kernel performance.
"""
from __future__ import annotations

import argparse
import json
import time

import torch
from morph import decompose_equation_cube


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(fn, device: torch.device, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    synchronize(device)
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    synchronize(device)
    return (time.perf_counter() - start) * 1000.0 / repeats


def make_cube(n: int, kind: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    a = torch.linspace(-1, 1, n, device=device, dtype=dtype)
    if kind == "random":
        return torch.randn(n, n, n, device=device, dtype=dtype)
    x, y, z = a[:, None, None], a[None, :, None], a[None, None, :]
    smooth = (1 + 0.25*x + 0.1*x.square()) * (1 - 0.2*y + 0.05*y.pow(3)) * (1 + 0.3*z + 0.1*z.square())
    if kind == "mixed":
        noise = torch.randn(n, n, n, device=device, dtype=dtype)
        return smooth + 0.02 * noise
    return smooth


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sizes", nargs="+", type=int, default=[16, 24, 32, 48, 64, 96])
    parser.add_argument("--degrees", nargs="+", type=int, default=[1, 2, 3, 4, 6, 8])
    parser.add_argument("--kinds", nargs="+", choices=["smooth", "mixed", "random"], default=["smooth", "mixed", "random"])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--residual-fractions", nargs="+", type=float, default=[0.01, 0.05, 0.10, 0.20])
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    dtype = getattr(torch, args.dtype)
    if args.threads < 1:
        raise SystemExit("--threads must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(20261214)

    for n in args.sizes:
        for kind in args.kinds:
            cube = make_cube(n, kind, device, dtype)
            x = torch.randn(args.batch, n, n, device=device, dtype=dtype)
            x_flat = x.reshape(args.batch, n*n)
            dense = lambda: torch.nn.functional.linear(x_flat, cube.reshape(n, n*n))
            dense_ms = timed(dense, device, 5, args.repeats)
            reference = dense()
            for degree in args.degrees:
                if degree < 0:
                    continue
                started = time.perf_counter()
                layer, report = decompose_equation_cube(
                    cube, degree_x=degree, degree_y=degree, degree_w=degree
                )
                fit_wall = time.perf_counter() - started
                equation = lambda: layer(x)
                equation_ms = timed(equation, device, 5, args.repeats)
                equation_output = equation()
                residual = cube - layer.dense_cube()
                residual_flat = residual.reshape(n, n*n)
                base_error = float((equation_output-reference).norm() / reference.norm().clamp_min(1e-30))
                row = {
                    "n": n, "kind": kind, "degree": degree, "batch": args.batch,
                    "device": str(device), "dtype": args.dtype,
                    "fit_seconds_reported": report.decomposition_seconds,
                    "fit_seconds_wall": fit_wall,
                    "dense_ms": dense_ms, "equation_ms": equation_ms,
                    "equation_speedup": dense_ms / equation_ms,
                    "relative_weight_error": report.relative_frobenius_error,
                    "relative_output_error": base_error,
                    "stored_value_ratio": report.parameter_ratio,
                    "equation_values": report.representation_parameters,
                    "dense_values": report.original_parameters,
                    "equation_bytes": report.representation_parameters * cube.element_size(),
                    "dense_bytes": cube.numel() * cube.element_size(),
                    "residual_l2_fraction": float(residual.norm() / cube.norm().clamp_min(1e-30)),
                }
                for fraction in args.residual_fractions:
                    if not 0 < fraction <= 1:
                        raise SystemExit("residual fractions must be in (0, 1]")
                    flat = residual_flat.flatten()
                    k = max(1, min(flat.numel(), int(flat.numel() * fraction)))
                    indices = torch.topk(flat.abs(), k, sorted=False).indices
                    values = flat[indices]
                    rows = torch.div(indices, n*n, rounding_mode="floor")
                    cols = indices.remainder(n*n)
                    sparse = torch.sparse_coo_tensor(
                        torch.stack((rows, cols)), values, size=(n, n*n),
                        device=device, dtype=dtype
                    ).coalesce()

                    def hybrid():
                        correction = torch.sparse.mm(sparse, x_flat.T).T
                        return equation_output + correction

                    hybrid_ms = timed(
                        lambda: layer(x) + torch.sparse.mm(sparse, x_flat.T).T,
                        device, 5, args.repeats
                    )
                    hybrid_output = hybrid()
                    hybrid_error = float((hybrid_output-reference).norm() / reference.norm().clamp_min(1e-30))
                    residual_bytes = (
                        sparse.indices().numel() * sparse.indices().element_size()
                        + sparse.values().numel() * sparse.values().element_size()
                    )
                    equation_bytes = report.representation_parameters * cube.element_size()
                    dense_bytes = cube.numel() * cube.element_size()
                    row[f"sparse_residual_{fraction:g}"] = {
                        "nnz": int(sparse._nnz()),
                        "stored_scalar_slots": int(report.representation_parameters + sparse._nnz()*3),
                        "residual_bytes": int(residual_bytes),
                        "total_representation_bytes": int(equation_bytes + residual_bytes),
                        "compression_ratio_bytes": float(dense_bytes / max(equation_bytes + residual_bytes, 1)),
                        "latency_ms": hybrid_ms,
                        "speedup": dense_ms / hybrid_ms,
                        "relative_output_error": hybrid_error,
                    }
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
