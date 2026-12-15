import torch
import torch.nn.functional as F

from morph.low_rank import fit_low_rank_residual


def test_low_rank_exact_matrix_reconstruction_with_zero_residual():
    torch.manual_seed(11)
    left = torch.randn(48, 4)
    right = torch.randn(4, 32)
    weight = left @ right
    operator, report = fit_low_rank_residual(
        weight, rank=4, residual_fraction=0.0, oversample=8, power_iterations=2
    )
    assert report.factor_parameters == 4 * (48 + 32)
    assert report.retained_residual_values == 0
    assert report.relative_weight_error < 1e-5
    x = torch.randn(7, 32)
    assert torch.allclose(operator(x), F.linear(x, weight), atol=2e-4, rtol=2e-4)


def test_low_rank_keeps_exact_top_five_percent_residual_and_reports_loss():
    torch.manual_seed(23)
    weight = torch.randn(96, 80)
    operator, report = fit_low_rank_residual(
        weight, rank=8, residual_fraction=0.05, oversample=8, power_iterations=1
    )
    assert report.retained_residual_values == int(weight.numel() * 0.05)
    assert report.residual_fraction <= 0.05
    assert report.residual_bitmap_bytes == (weight.numel() + 7) // 8
    assert report.encoded_bytes == (
        report.factor_bytes + report.residual_bitmap_bytes + report.residual_value_bytes
    )
    assert report.relative_weight_error > 0.0
    x = torch.randn(5, 80)
    expected = F.linear(x, operator.dense_weight())
    assert torch.allclose(operator(x), expected, atol=1e-5, rtol=1e-5)


def test_low_rank_rejects_invalid_rank_and_residual_fraction():
    weight = torch.randn(8, 8)
    for kwargs in ({"rank": 0}, {"rank": 9}, {"rank": 2, "residual_fraction": 1.1}):
        try:
            fit_low_rank_residual(weight, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid options were accepted: {kwargs}")
