import torch
import torch.nn.functional as F

from morph import KroneckerLinear, decompose_kronecker


def test_exact_kronecker_recovery_and_forward():
    torch.manual_seed(7)
    a = torch.randn(8, 4)
    b = torch.randn(8, 4)
    weight = torch.kron(a, b)
    layer, report = decompose_kronecker(
        weight, out_factors=(8, 8), in_factors=(4, 4), max_relative_error=1e-10
    )
    x = torch.randn(5, 16)
    expected = F.linear(x, weight)
    actual = layer(x)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
    assert report.relative_frobenius_error < 1e-10
    assert report.retained_terms == 1


def test_sum_of_kronecker_products():
    torch.manual_seed(8)
    a1, b1 = torch.randn(4, 2), torch.randn(4, 2)
    a2, b2 = torch.randn(4, 2), torch.randn(4, 2)
    weight = torch.kron(a1, b1) + torch.kron(a2, b2)
    layer, report = decompose_kronecker(
        weight, out_factors=(4, 4), in_factors=(2, 2), max_relative_error=1e-9
    )
    x = torch.randn(3, 4)
    assert torch.allclose(layer(x), F.linear(x, weight), atol=1e-5, rtol=1e-5)
    assert report.retained_terms == 2


def test_bias_and_batch_dimensions():
    torch.manual_seed(9)
    weight = torch.kron(torch.randn(2, 2), torch.randn(2, 2))
    bias = torch.randn(4)
    layer, _ = decompose_kronecker(
        weight, out_factors=(2, 2), in_factors=(2, 2), bias=bias
    )
    x = torch.randn(2, 3, 4)
    assert torch.allclose(layer(x), F.linear(x, weight, bias), atol=1e-5, rtol=1e-5)


def test_dense_weight_is_validation_only():
    layer = KroneckerLinear(torch.randn(2, 3, 4), torch.randn(2, 5, 6))
    assert layer.dense_weight().shape == (15, 24)
    assert layer(torch.randn(7, 24)).shape == (7, 15)
