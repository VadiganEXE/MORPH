import torch
import torch.nn.functional as F

from morph import decompose_sequential


def test_sequential_residual_gets_a_fresh_equation_fit():
    torch.manual_seed(101)
    a1 = torch.randn(2, 2, dtype=torch.float64)
    b1 = torch.randn(4, 4, dtype=torch.float64)
    a2 = torch.randn(2, 2, dtype=torch.float64)
    b2 = torch.randn(4, 4, dtype=torch.float64)
    weight = (torch.kron(a1, b1) + torch.kron(a2, b2)).float()

    model, report = decompose_sequential(
        weight, max_stages=3, max_degree=0, max_kron_terms=1,
        min_relative_improvement=1e-7, keep_dense_residual=True,
    )
    assert len(report.stages) >= 2
    assert report.stages[0].method.startswith("kronecker")
    assert report.stages[1].method.startswith("kronecker")
    assert report.stages[1].relative_residual_after < report.stages[0].relative_residual_after
    assert report.relative_reconstruction_error < 1e-10
    assert report.total_parameters == report.equation_parameters + report.residual_parameters
    assert report.parameter_ratio > 0

    inputs = torch.randn(5, 8)
    assert torch.allclose(model(inputs), F.linear(inputs, weight), atol=1e-5, rtol=1e-5)


def test_sequential_no_stages_falls_back_to_exact_dense_residual():
    torch.manual_seed(102)
    weight = torch.randn(7, 9, dtype=torch.float16)
    model, report = decompose_sequential(weight, max_stages=0)
    assert report.equation_parameters == 0
    assert report.residual_parameters == weight.numel()
    assert torch.equal(model.represented_weight().half(), weight)
