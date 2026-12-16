import math

import torch

from morph.inventor import invent_equations


def test_invents_unseen_sinusoidal_equation_and_reduces_residual():
    rows, cols = 32, 40
    y = torch.linspace(-1, 1, rows)[:, None]
    x = torch.linspace(-1, 1, cols)[None, :]
    weight = (0.8 * torch.sin(2.2 * x + 1.1 * y + 0.35)).float()
    report = invent_equations(
        weight, max_equations=2, population_size=28, generations=3,
        optimization_steps=120, min_validation_r2=0.02, seed=7,
    )
    assert report.candidate_count > 0
    assert report.equations
    assert report.validation_error < 0.10
    assert report.residual_bytes == weight.numel() * weight.element_size()


def test_random_matrix_does_not_claim_equation_compression():
    torch.manual_seed(91)
    weight = torch.randn(24, 32)
    report = invent_equations(
        weight, max_equations=2, population_size=20, generations=2,
        optimization_steps=35, min_validation_r2=0.08, seed=9,
    )
    assert report.relative_error < 1e-5  # lossless residual preserves the source
    assert report.residual_bytes == weight.numel() * weight.element_size()
    assert report.represented_bytes >= report.original_bytes


def test_equation_payload_and_residual_accounting_are_explicit():
    rows, cols = 20, 24
    y = torch.linspace(-1, 1, rows)[:, None]
    x = torch.linspace(-1, 1, cols)[None, :]
    weight = (x + 0.4 * y).half()
    report = invent_equations(
        weight, max_equations=1, population_size=16, generations=2,
        optimization_steps=35, min_validation_r2=0.01, seed=11,
    )
    assert report.original_bytes == weight.numel() * 2
    assert report.residual_bytes == weight.numel() * 2
    assert report.represented_bytes == report.equation_bytes + report.residual_bytes
