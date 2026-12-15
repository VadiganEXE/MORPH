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
    assert report.relative_reconstruction_error < 1e-6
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



def test_sequential_inference_uses_fp32_factors_and_accumulation():
    torch.manual_seed(103)
    weight = torch.randn(16, 16, dtype=torch.float16)
    model, _ = decompose_sequential(weight, max_stages=1, max_degree=0,
                                    max_kron_terms=1, keep_dense_residual=True)
    assert all(buf.dtype == torch.float32 for stage in model.stages for buf in stage.buffers())
    assert model.residual is None or model.residual.dtype == torch.float16
    x = torch.randn(3, 16, dtype=torch.float16)
    actual = model(x)
    reference = F.linear(x, weight)
    assert actual.dtype == torch.float16
    assert torch.isfinite(actual).all()
    assert torch.allclose(actual.float(), reference.float(), atol=2e-2, rtol=2e-2)


def test_zero_residual_is_removed_at_construction():
    from morph.sequential import SequentialEquationLinear

    model = SequentialEquationLinear([], torch.zeros(4, 4, dtype=torch.float16))
    assert model.residual is None
    x = torch.randn(2, 4)
    assert torch.equal(model(x), torch.zeros(2, 4))



def test_sequential_reports_candidate_bank_counts():
    torch.manual_seed(104)
    weight = torch.randn(16, 16)
    _, report = decompose_sequential(
        weight, max_stages=1, max_degree=2, max_kron_terms=3,
        min_relative_improvement=0.0, keep_dense_residual=True,
    )
    # 3x3 polynomial settings plus three rank prefixes for each ordered
    # factor-layout pair. 16 has three divisors greater than one.
    assert report.candidates_generated == 9 + 3 * 3 * 3
    assert report.candidates_evaluated <= report.candidates_generated
    assert report.candidates_rejected <= report.candidates_evaluated
    assert report.stages[0].candidates_generated == report.candidates_generated
    assert report.candidate_fit_failures >= 0
