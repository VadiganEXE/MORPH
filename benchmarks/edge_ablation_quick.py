"""Fast full-3D versus edge-ablated equation benchmark.

The edge ablation zeros only the 12 edge coefficient regions. Corners, faces,
and volume coefficients remain untouched. No dense residual is used; errors
are measured against the original cube so this isolates the edge contribution.
"""
from __future__ import annotations

import copy
import json
import time

import torch
import torch.nn.functional as F
from morph import decompose_equation_cube


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(fn, device: torch.device, repeats: int = 3) -> float:
    fn()
    sync(device)
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    sync(device)
    return (time.perf_counter() - start) * 1000.0 / repeats


def cube_data(n: int, kind: str, device: torch.device) -> torch.Tensor:
    axis = torch.linspace(-1, 1, n, device=device, dtype=torch.float32)
    x, y, z = axis[:, None, None], axis[None, :, None], axis[None, None, :]
    smooth = (1 + .25*x + .1*x.square()) * (1 - .2*y + .05*y.pow(3)) * (1 + .3*z + .1*z.square())
    if kind == "smooth":
        return smooth
    noise = torch.randn_like(smooth)
    if kind == "mixed":
        return smooth + .02 * noise
    return noise


def without_edges(layer):
    ablated = copy.deepcopy(layer)
    qx, qy, qw = (basis.shape[1] - 2 for basis in
                  (layer.basis_x, layer.basis_y, layer.basis_w))
    coeff = ablated.coefficient_matrix.reshape(2 + qx, 2 + qy, 2 + qw)
    coeff[2:, :2, :2] = 0
    coeff[:2, 2:, :2] = 0
    coeff[:2, :2, 2:] = 0
    return ablated


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(20261215)
    device = torch.device("cpu")
    for n in (16, 32, 64):
        for kind in ("smooth", "mixed", "random"):
            weight = cube_data(n, kind, device)
            x = torch.randn(1, n, n, device=device)
            reference = F.linear(x.reshape(1, n*n), weight.reshape(n, n*n))
            dense_ms = measure(lambda: F.linear(x.reshape(1, n*n), weight.reshape(n, n*n)), device)
            for degree in (1, 2, 3):
                started = time.perf_counter()
                full, report = decompose_equation_cube(
                    weight, degree_x=degree, degree_y=degree, degree_w=degree
                )
                fit_ms = (time.perf_counter() - started) * 1000
                edge_free = without_edges(full)
                full_fn = lambda: full(x)
                no_edge_fn = lambda: edge_free(x)
                full_out, no_edge_out = full_fn(), no_edge_fn()
                full_ms = measure(full_fn, device)
                no_edge_ms = measure(no_edge_fn, device)
                denom = reference.norm().clamp_min(1e-30)
                qx, qy, qw = (basis.shape[1] - 2 for basis in
                             (full.basis_x, full.basis_y, full.basis_w))
                coeff_view = full.coefficient_matrix.reshape(2 + qx, 2 + qy, 2 + qw)
                edge_values = (coeff_view[2:, :2, :2].numel()
                    + coeff_view[:2, 2:, :2].numel()
                    + coeff_view[:2, :2, 2:].numel())
                result = {
                    "n": n, "kind": kind, "degree": degree,
                    "fit_ms": round(fit_ms, 4),
                    "dense_ms": round(dense_ms, 6),
                    "full_3d_ms": round(full_ms, 6),
                    "without_edges_ms": round(no_edge_ms, 6),
                    "full_speedup": round(dense_ms / max(full_ms, 1e-12), 4),
                    "without_edges_speedup": round(dense_ms / max(no_edge_ms, 1e-12), 4),
                    "full_relative_output_error": float((full_out-reference).norm()/denom),
                    "without_edges_relative_output_error": float((no_edge_out-reference).norm()/denom),
                    "edge_ablation_error_delta": float((no_edge_out-full_out).norm()/denom),
                    "stored_values_full": int(full.coefficient_matrix.numel()
                        + full.basis_x.numel() + full.basis_y.numel() + full.basis_w.numel()),
                    "active_values_without_edges": int(edge_free.coefficient_matrix.numel()
                        - edge_values + edge_free.basis_x.numel()
                        + edge_free.basis_y.numel() + edge_free.basis_w.numel()),
                }
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
