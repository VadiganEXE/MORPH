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
