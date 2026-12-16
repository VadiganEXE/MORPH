import torch

torch.set_num_threads(1)

from morph.masked import _pack_mask, _unpack_mask, decode_masked, fit_masked_svd_equation


def test_packed_mask_round_trip_non_multiple_of_eight():
    mask = torch.tensor([1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1], dtype=torch.bool)
    packed = _pack_mask(mask)
    decoded = _unpack_mask(packed, mask.numel())
    assert torch.equal(decoded, mask)
    assert len(packed) == 2


def test_masked_representation_overrides_wrong_predictions_with_absolute_values():
    rows, cols = 24, 32
    y = torch.linspace(-1.0, 1.0, rows)[:, None]
    x = torch.linspace(-1.0, 1.0, cols)[None, :]
    left = torch.linspace(-0.8, 0.9, rows)[:, None]
    right = torch.linspace(0.7, -0.6, cols)[None, :]
    base = 1.3 * left @ right + 0.22 * torch.sin(2.2 * x + 1.1 * y + 0.35)
    weight = base.float()
    weight[2, 7] += 0.8
    weight[9, 21] -= 0.65
    weight[19, 3] += 0.55

    report = fit_masked_svd_equation(
        weight, rank=1, max_relative_error=0.05, max_equations=2,
        population_size=28, generations=3, optimization_steps=100,
        min_validation_r2=0.02, seed=7,
    )
    decoded = decode_masked(report.to_bytes())
    assert torch.equal(decoded, report.reconstruction)
    assert report.relative_error <= 0.050001
    assert abs(report.hit_rate - (1.0 - report.override_count / weight.numel())) < 1e-12
    # All injected outliers must be overridden, so a wrong equation prediction
    # cannot leak through at these coordinates.
    for r, c in ((2, 7), (9, 21), (19, 3)):
        assert report.override_mask[r, c]
        assert decoded[r, c] == weight[r, c]
    assert report.mask_bytes == (weight.numel() + 7) // 8
    import zlib
    assert report.compressed_payload_bytes == len(zlib.compress(report.payload, 9))
    assert report.equation_bytes == 4 + sum(
        4 + len(__import__("morph.inventor", fromlist=["encode_equation"]).encode_equation(eq))
        for eq in report.equations
    )
    assert report.payload_bytes == (
        report.equation_bytes + report.svd_bytes + report.mask_bytes
        + report.override_value_bytes + 3 * 4 + 28
    )
    print({
        "equations": len(report.equations),
        "candidates": report.candidate_count,
        "hit_rate": report.hit_rate,
        "overrides": report.override_count,
        "epsilon": report.epsilon,
        "relative_error": report.relative_error,
        "raw_payload": report.payload_bytes,
        "compressed_payload": report.compressed_payload_bytes,
        "original_zlib": report.original_compressed_bytes,
        "ratio_vs_zlib": report.compression_ratio,
        "seconds": report.search_seconds,
    })


def test_masked_decoder_rejects_truncated_payload():
    try:
        decode_masked(b"MRP2")
    except ValueError as exc:
        assert "truncated" in str(exc)
    else:
        raise AssertionError("truncated payload accepted")


def test_zero_equation_mode_is_valid_svd_only_control():
    weight = torch.randn(16, 20, dtype=torch.float32)
    report = fit_masked_svd_equation(
        weight, rank=2, max_relative_error=0.1, max_equations=0,
        seed=11,
    )
    assert report.equations == ()
    assert report.candidate_count == 0
    assert torch.equal(report.decode(), report.reconstruction)
    assert report.relative_error <= 0.100001

def test_rank_zero_decodes_without_svd_factors():
    weight = torch.randn(12, 16, dtype=torch.float16)
    report = fit_masked_svd_equation(
        weight, rank=0, max_relative_error=0.05, max_equations=0, seed=19,
    )
    assert report.rank == 0
    assert report.svd_bytes == 0
    assert torch.equal(report.decode(), report.reconstruction)
    assert report.relative_error <= 0.050001
\n