import torch
import torch.nn.functional as F

from morph import decompose_equation_table, decompose_equation_cube


def test_2d_equation_table_exact_full_basis_and_direct_forward():
    torch.manual_seed(101)
    weight = torch.randn(5, 4, dtype=torch.float64)
    layer, report = decompose_equation_table(weight, degree_out=4, degree_in=3)
    x = torch.randn(7, 4, dtype=torch.float64)
    assert torch.allclose(layer(x), F.linear(x, weight), atol=1e-9, rtol=1e-9)
    assert report.relative_frobenius_error < 1e-9
    assert torch.allclose(layer.dense_weight(), weight, atol=1e-9, rtol=1e-9)


def test_2d_equation_table_approximation_uses_fewer_coefficients():
    torch.manual_seed(102)
    out_n, in_n = 32, 24
    xo = torch.linspace(-1, 1, out_n, dtype=torch.float64)
    xi = torch.linspace(-1, 1, in_n, dtype=torch.float64)
    weight = (1 + xo[:, None] + 0.3 * xo[:, None] ** 2) * (1 + 2 * xi[None, :] + 0.4 * xi[None, :] ** 2)
    layer, report = decompose_equation_table(weight, degree_out=2, degree_in=2)
    x = torch.randn(3, in_n, dtype=torch.float64)
    assert torch.allclose(layer(x), F.linear(x, weight), atol=1e-8, rtol=1e-8)
    assert report.representation_parameters < report.original_parameters


def test_3d_cube_exact_full_hierarchical_basis_and_direct_contract():
    torch.manual_seed(103)
    cube = torch.randn(3, 3, 3, dtype=torch.float64)
    layer, report = decompose_equation_cube(cube, degree_x=1, degree_y=1, degree_w=1)
    x = torch.randn(4, 3, 3, dtype=torch.float64)
    expected = torch.einsum("...ij,oij->...o", x, cube)
    assert torch.allclose(layer(x), expected, atol=1e-8, rtol=1e-8)
    assert torch.allclose(layer.dense_cube(), cube, atol=1e-8, rtol=1e-8)
    assert report.relative_frobenius_error < 1e-8


def test_3d_cube_fits_separable_smooth_tensor_with_compact_coefficients():
    x = torch.linspace(-1, 1, 12, dtype=torch.float64)
    y = torch.linspace(-1, 1, 10, dtype=torch.float64)
    w = torch.linspace(-1, 1, 8, dtype=torch.float64)
    cube = (1 + x[:, None, None] + 0.2 * x[:, None, None] ** 2) * (1 + y[None, :, None]) * (1 + 0.5 * w[None, None, :] + 0.25 * w[None, None, :] ** 2)
    layer, report = decompose_equation_cube(cube, degree_x=2, degree_y=1, degree_w=2)
    probe = torch.randn(2, 10, 8, dtype=torch.float64)
    expected = torch.einsum("...ij,oij->...o", probe, cube)
    assert torch.allclose(layer(probe), expected, atol=1e-8, rtol=1e-8)
    assert report.representation_parameters < report.original_parameters


def test_cube_bias_and_shape_validation():
    cube = torch.randn(4, 3, 2)
    bias = torch.randn(4)
    layer, _ = decompose_equation_cube(cube, degree_x=1, degree_y=1, degree_w=1, bias=bias)
    x = torch.randn(5, 3, 2)
    expected = torch.einsum("...ij,oij->...o", x, cube) + bias
    assert torch.allclose(layer(x), expected, atol=1e-5, rtol=1e-5)
    try:
        layer(torch.randn(5, 3, 3))
    except ValueError:
        pass
    else:
        raise AssertionError("wrong input cube shape should fail")


def test_3d_separable_projection_handles_larger_non_cubic_tensor():
    torch.manual_seed(104)
    nx, ny, nw = 64, 48, 32
    ax = torch.linspace(-1, 1, nx, dtype=torch.float64)
    ay = torch.linspace(-1, 1, ny, dtype=torch.float64)
    aw = torch.linspace(-1, 1, nw, dtype=torch.float64)
    cube = (
        (1 + 0.2 * ax[:, None, None] + 0.1 * ax[:, None, None] ** 2)
        * (1 - 0.3 * ay[None, :, None] + 0.05 * ay[None, :, None] ** 3)
        * (1 + 0.4 * aw[None, None, :] + 0.1 * aw[None, None, :] ** 2)
    )
    layer, report = decompose_equation_cube(cube, degree_x=2, degree_y=3, degree_w=2)
    probe = torch.randn(3, ny, nw, dtype=torch.float64)
    expected = torch.einsum("...ij,oij->...o", probe, cube)
    assert report.relative_frobenius_error < 1e-10
    assert report.decomposition_seconds > 0
    assert report.representation_parameters < report.original_parameters
    assert torch.allclose(layer(probe), expected, atol=1e-8, rtol=1e-8)


def test_3d_random_control_reports_uncompressed_residual():
    torch.manual_seed(105)
    cube = torch.randn(24, 20, 16, dtype=torch.float64)
    _, report = decompose_equation_cube(cube, degree_x=2, degree_y=2, degree_w=2)
    assert report.relative_frobenius_error > 0.8
    assert report.decomposition_seconds > 0


def test_3d_full_basis_recovers_arbitrary_small_cube():
    torch.manual_seed(106)
    cube = torch.randn(5, 4, 3, dtype=torch.float64)
    layer, report = decompose_equation_cube(cube, degree_x=4, degree_y=3, degree_w=2)
    probe = torch.randn(2, 4, 3, dtype=torch.float64)
    expected = torch.einsum("...ij,oij->...o", probe, cube)
    assert report.relative_frobenius_error < 1e-9
    assert torch.allclose(layer(probe), expected, atol=1e-8, rtol=1e-8)


def test_3d_equation_cube_direct_gemm_path_supports_multiple_leading_dimensions():
    torch.manual_seed(107)
    cube = torch.randn(7, 5, 4, dtype=torch.float64)
    bias = torch.randn(7, dtype=torch.float64)
    layer, _ = decompose_equation_cube(cube, degree_x=6, degree_y=4, degree_w=3, bias=bias)
    x = torch.randn(2, 3, 5, 4, dtype=torch.float64)
    expected = torch.einsum("...ij,oij->...o", x, cube) + bias
    assert torch.allclose(layer(x), expected, atol=1e-8, rtol=1e-8)


def test_3d_equation_cube_unbatched_input():
    torch.manual_seed(108)
    cube = torch.randn(6, 4, 3, dtype=torch.float64)
    layer, _ = decompose_equation_cube(cube, degree_x=5, degree_y=3, degree_w=2)
    x = torch.randn(4, 3, dtype=torch.float64)
    expected = torch.einsum("ij,oij->o", x, cube)
    assert torch.allclose(layer(x), expected, atol=1e-8, rtol=1e-8)
