import torch
import torch.nn.functional as F
from morph.symbolic import symbolic_regression


def test_recovers_planted_separable_symbolic_terms():
    n, m = 48, 64
    i = torch.linspace(-1, 1, n, dtype=torch.float64)
    j = torch.linspace(-1, 1, m, dtype=torch.float64)
    w = 2.5 * torch.outer(torch.sin(torch.pi * 2 * i), torch.cos(torch.pi * 3 * j))
    w += 0.7 * torch.outer(i, j)
    layer, report = symbolic_regression(w, max_terms=4, residual=True)
    x = torch.randn(5, m, dtype=torch.float64)
    assert torch.allclose(layer(x), F.linear(x, w), atol=2e-5, rtol=2e-5)
    assert report.terms >= 2
    assert report.residual_parameters == w.numel()


def test_random_matrix_keeps_exact_residual():
    torch.manual_seed(9)
    w = torch.randn(24, 32, dtype=torch.float32)
    layer, report = symbolic_regression(w, max_terms=8, residual=True)
    x = torch.randn(3, 32)
    assert torch.allclose(layer(x), F.linear(x, w), atol=2e-5, rtol=2e-5)
    assert report.residual_parameters == w.numel()
    assert report.relative_error > 0


def test_equation_only_is_explicitly_approximate():
    n = 32
    i = torch.linspace(-1, 1, n)
    w = torch.outer(i, i)
    layer, report = symbolic_regression(w, max_terms=4, residual=False)
    x = torch.randn(2, n)
    assert layer.residual is None
    assert torch.allclose(layer(x), F.linear(x, w), atol=2e-5, rtol=2e-5)
    assert report.residual_parameters == 0
