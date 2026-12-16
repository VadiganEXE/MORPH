import torch

torch.set_num_threads(1)

from morph.hybrid import fit_svd_equation_sparse


def test_svd_equation_sparse_pipeline_preserves_sparse_outliers():
    rows, cols = 24, 32
    y = torch.linspace(-1.0, 1.0, rows)[:, None]
    x = torch.linspace(-1.0, 1.0, cols)[None, :]
    left = torch.linspace(-0.8, 0.9, rows)[:, None]
    right = torch.linspace(0.7, -0.6, cols)[None, :]
    low_rank = 1.3 * left @ right
    equation_pattern = 0.22 * torch.sin(2.2 * x + 1.1 * y + 0.35)
    weight = (low_rank + equation_pattern).float()
    # Deliberate equation exceptions at exact coordinates.
    weight[2, 7] += 0.8
    weight[9, 21] -= 0.65
    weight[19, 3] += 0.55
    report = fit_svd_equation_sparse(
        weight,
        rank=1,
        max_relative_error=0.01,
        max_equations=2,
        population_size=28,
        generations=3,
        optimization_steps=120,
        min_validation_r2=0.02,
        seed=7,
    )
    print({
        "rank": report.rank,
        "equations": [equation.expression for equation in report.equations],
        "candidate_count": report.candidate_count,
        "sparse_corrections": report.correction_indices.numel(),
        "equation_bytes": report.equation_bytes,
        "svd_bytes": report.svd_bytes,
        "sparse_bytes": report.sparse_bytes,
        "payload_bytes": report.payload_bytes,
        "compressed_payload_bytes": report.compressed_payload_bytes,
        "original_compressed_bytes": report.original_compressed_bytes,
        "relative_error": report.relative_error,
        "compression_ratio": report.compression_ratio,
    })
    assert report.equations
    assert report.correction_indices.numel() >= 3
    assert report.relative_error <= 0.0101
    decoded = report.decode()
    assert torch.equal(decoded, report.reconstruction)
    assert torch.linalg.vector_norm(decoded.float() - weight) / torch.linalg.vector_norm(weight) <= 0.0101
    # The exact sparse corrections must repair the deliberately injected
    # positions, rather than letting the equation's predictions leak there.
    assert abs(float(report.reconstruction[2, 7] - weight[2, 7])) < 0.01
    assert abs(float(report.reconstruction[9, 21] - weight[9, 21])) < 0.01
    assert abs(float(report.reconstruction[19, 3] - weight[19, 3])) < 0.01


def test_sparse_correction_budget_keeps_only_large_residuals():
    from morph.hybrid import _select_sparse_corrections

    residual = torch.tensor([[10.0, 0.1], [-8.0, 0.05]], dtype=torch.float64)
    indices, values = _select_sparse_corrections(residual, allowed_error=0.01)
    reconstructed = torch.zeros_like(residual).reshape(-1)
    reconstructed[indices] = values.to(torch.float64)
    error = torch.linalg.vector_norm(residual.reshape(-1) - reconstructed)
    assert error / torch.linalg.vector_norm(residual) <= 0.0101
    assert indices.numel() < residual.numel()


def test_hybrid_storage_tradeoff_at_five_percent_error():
    rows, cols = 24, 32
    y = torch.linspace(-1.0, 1.0, rows)[:, None]
    x = torch.linspace(-1.0, 1.0, cols)[None, :]
    left = torch.linspace(-0.8, 0.9, rows)[:, None]
    right = torch.linspace(0.7, -0.6, cols)[None, :]
    weight = (1.3 * left @ right + 0.22 * torch.sin(2.2 * x + 1.1 * y + 0.35)).float()
    weight[2, 7] += 0.8
    weight[9, 21] -= 0.65
    weight[19, 3] += 0.55
    report = fit_svd_equation_sparse(
        weight,
        rank=1,
        max_relative_error=0.05,
        max_equations=2,
        population_size=28,
        generations=3,
        optimization_steps=120,
        min_validation_r2=0.02,
        seed=7,
    )
    print({
        "five_percent_error_equations": len(report.equations),
        "five_percent_sparse_corrections": report.correction_indices.numel(),
        "five_percent_payload_bytes": report.payload_bytes,
        "five_percent_compressed_payload_bytes": report.compressed_payload_bytes,
        "five_percent_original_zlib_bytes": report.original_compressed_bytes,
        "five_percent_ratio_vs_zlib": report.compression_ratio,
        "five_percent_relative_error": report.relative_error,
    })
    assert report.relative_error <= 0.0501
    assert torch.equal(report.decode(), report.reconstruction)
