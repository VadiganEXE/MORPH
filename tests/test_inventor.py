import math

import torch

torch.set_num_threads(1)

from morph.inventor import invent_equations

from morph.inventor import _seed_population


def test_seed_bank_contains_multiple_equation_families():
    population = _seed_population(__import__("random").Random(123))
    assert len(population) > 256
    roots = {node[0] for node, _ in population}
    assert {"sin", "cos", "tanh", "mul", "add", "square"} <= roots
    # Diversity must survive a small configured population, not just exist
    # somewhere after the caller truncates the seed bank.
    small = population[:28]
    small_roots = {node[0] for node, _ in small}
    assert len(small_roots) >= 4



def test_invents_unseen_sinusoidal_equation_and_reduces_residual():
    rows, cols = 32, 40
    y = torch.linspace(-1, 1, rows)[:, None]
    x = torch.linspace(-1, 1, cols)[None, :]
    weight = (0.8 * torch.sin(2.2 * x + 1.1 * y + 0.35)).float()
    report = invent_equations(
        weight, max_equations=2, population_size=28, generations=3,
        optimization_steps=120, min_validation_r2=0.02, seed=7,
    )
    print({
        "discovered_equations": [equation.expression for equation in report.equations],
        "candidate_count": report.candidate_count,
        "validation_error": report.validation_error,
        "relative_error": report.relative_error,
        "equation_bytes": report.equation_bytes,
        "residual_bytes": report.residual_bytes,
        "residual_compressed_bytes": report.residual_compressed_bytes,
        "original_compressed_bytes": report.original_compressed_bytes,
        "represented_compressed_bytes": report.represented_compressed_bytes,
        "storage_ratio_vs_zlib": report.storage_ratio_vs_zlib,
        "represented_bytes": report.represented_bytes,
        "original_bytes": report.original_bytes,
        "storage_ratio": report.storage_ratio,
        "seconds": report.train_seconds,
    })
    assert report.candidate_count > 0
    assert report.equations
    assert report.validation_error < 1e-6
    assert report.relative_error < 1e-6
    assert report.storage_ratio_vs_zlib > 1.0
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
    assert report.represented_compressed_bytes == report.equation_bytes + report.residual_compressed_bytes



def test_sequential_residual_search_discovers_two_equations():
    rows, cols = 24, 32
    y = torch.linspace(-1, 1, rows)[:, None]
    x = torch.linspace(-1, 1, cols)[None, :]
    first = 0.7 * torch.sin(2.2 * x + 1.1 * y + 0.35)
    second = 0.3 * torch.sin(3.0 * x + 1.0 * y + 0.2)
    weight = (first + second).float()
    report = invent_equations(
        weight,
        max_equations=3,
        population_size=28,
        generations=3,
        optimization_steps=120,
        min_validation_r2=0.02,
        max_relative_error=1e-5,
        seed=17,
    )
    print({
        "sequential_equations": [equation.expression for equation in report.equations],
        "equation_count": len(report.equations),
        "candidate_count": report.candidate_count,
        "validation_error": report.validation_error,
        "relative_error": report.relative_error,
        "storage_ratio_vs_zlib": report.storage_ratio_vs_zlib,
        "seconds": report.train_seconds,
    })
    assert len(report.equations) >= 2
    assert report.validation_error < 0.02
    assert report.relative_error < 1e-6
