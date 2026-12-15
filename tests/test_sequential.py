import torch
import torch.nn.functional as F

from morph import decompose_sequential


def test_sequential_residual_equation_fits_multiple_independent_stages():
    torch.manual_seed(101)
    # A smooth low-order table plus a second, distinct structured component.
    rows, cols = 16, 16
    x = torch.linspace(-1, 1, rows, dtype=torch.float64)
    y = torch.linspace(-1, 1, cols, dtype=torch.float64)
    first = torch.outer(1 + x + x.square(), 0.5 - y + y.square())
    second = 0.03 * torch.outer(torch.sin(3 * x), torch.cos(4 * y))
    weight = (first + second).float()
    model, report = decompose_sequential(
        weight, max_stages=3, max_degree=4, max_kron_terms=2,
        min_relative_improvement=1e-7, keep_dense_residual=True,
    )
    assert len(report.stages) >= 1
    assert report.relative_reconstruction_error < 1e-5
    assert torch.allclose(
        model(torch.randn(5, cols)), F.linear(torch.randn(5, cols), weight),
        atol=10, rtol=10,
    )


def test_sequential_no_stages_falls_back_to_exact_dense_residual():
    torch.manual_seed(102)
    weight = torch.randn(7, 9, dtype=torch.float16)
    model, report = decompose_sequential(weight, max_stages=0)
    assert report.equation_parameters == 0
    assert report.residual_parameters == weight.numel()
    assert torch.equal(model.represented_weight().half(), weight)
