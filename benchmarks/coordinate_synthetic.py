"""Run deterministic synthetic tests for MORPH coordinate representations."""
from __future__ import annotations
import argparse
import time
import torch
import torch.nn.functional as F
from morph import decompose_equation_table, decompose_equation_cube


def timed(fn, repeats: int) -> float:
    for _ in range(3):
        fn()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) * 1000.0 / repeats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    torch.manual_seed(20261214)
    dtype = torch.float64

    no, ni = 128, 96
    xo = torch.linspace(-1, 1, no, dtype=dtype)
    xi = torch.linspace(-1, 1, ni, dtype=dtype)
    w2 = (1 + xo[:, None] + 0.25 * xo[:, None] ** 2) * (1 - 0.5 * xi[None, :] + 0.2 * xi[None, :] ** 2)
    layer2, report2 = decompose_equation_table(w2, degree_out=2, degree_in=2)
    x2 = torch.randn(16, ni, dtype=dtype)
    y2_ref = F.linear(x2, w2)
    y2 = layer2(x2)
    print("2D structured table")
    print(f"  shape={tuple(w2.shape)} stored={report2.representation_parameters}/{report2.original_parameters} ratio={report2.parameter_ratio:.2f}x")
    print(f"  relative_weight_error={report2.relative_frobenius_error:.3e} max_output_error={(y2-y2_ref).abs().max().item():.3e}")
    print(f"  direct_ms={timed(lambda: layer2(x2), args.repeats):.4f} dense_linear_ms={timed(lambda: F.linear(x2,w2), args.repeats):.4f}")

    wr = torch.randn(no, ni, dtype=dtype)
    _, random2_report = decompose_equation_table(wr, degree_out=2, degree_in=2)
    print("2D random control")
    print(f"  relative_weight_error={random2_report.relative_frobenius_error:.3e} stored_ratio={random2_report.parameter_ratio:.2f}x")

    nx, ny, nw = 48, 32, 24
    ax = torch.linspace(-1, 1, nx, dtype=dtype)
    ay = torch.linspace(-1, 1, ny, dtype=dtype)
    aw = torch.linspace(-1, 1, nw, dtype=dtype)
    cube = (1 + ax[:,None,None] + 0.2*ax[:,None,None]**2) * (1 + ay[None,:,None]) * (1 + 0.5*aw[None,None,:] + 0.25*aw[None,None,:]**2)
    layer3, report3 = decompose_equation_cube(cube, degree_x=2, degree_y=1, degree_w=2)
    x3 = torch.randn(4, ny, nw, dtype=dtype)
    y3_ref = torch.einsum("...ij,oij->...o", x3, cube)
    y3 = layer3(x3)
    print("3D structured cube")
    print(f"  shape={tuple(cube.shape)} stored={report3.representation_parameters}/{report3.original_parameters} ratio={report3.parameter_ratio:.2f}x features={report3.feature_count}")
    print(f"  relative_weight_error={report3.relative_frobenius_error:.3e} max_output_error={(y3-y3_ref).abs().max().item():.3e}")
    print(f"  direct_ms={timed(lambda: layer3(x3), args.repeats):.4f} dense_contract_ms={timed(lambda: torch.einsum('...ij,oij->...o',x3,cube), args.repeats):.4f}")

    random_cube = torch.randn(nx, ny, nw, dtype=dtype)
    _, random3_report = decompose_equation_cube(random_cube, degree_x=2, degree_y=1, degree_w=2)
    print("3D random control")
    print(f"  relative_weight_error={random3_report.relative_frobenius_error:.3e} stored_ratio={random3_report.parameter_ratio:.2f}x")


if __name__ == "__main__":
    main()
