import torch
import torch.nn as nn
import torch.nn.functional as F

from morph.moe import (
    QWEN4_35B_A3B,
    SwiGLUExpert,
    build_expert_from_dense,
    make_expert_representation,
)


def test_qwen4_expert_dimensions_and_storage():
    spec = QWEN4_35B_A3B
    assert spec.parameters_per_expert == 3_145_728
    assert spec.bytes_per_expert(torch.float16) == 6 * 1024 * 1024
    assert spec.total_routed_experts == 10_240


def test_swiglu_expert_matches_dense_reference():
    torch.manual_seed(401)
    h, m = 16, 8
    gate = nn.Linear(h, m, bias=False)
    up = nn.Linear(h, m, bias=False)
    down = nn.Linear(m, h, bias=False)
    expert, report = make_expert_representation(gate, up, down)
    x = torch.randn(5, h)
    expected = F.linear(F.silu(F.linear(x, gate.weight)) * F.linear(x, up.weight), down.weight)
    assert torch.allclose(expert(x), expected, atol=1e-6, rtol=1e-6)
    assert report.original_parameters == 3 * h * m
    assert report.represented_bytes == report.original_bytes


def test_dense_builder_applies_projection_biases_in_correct_places():
    torch.manual_seed(402)
    h, m = 12, 7
    gate = torch.randn(m, h)
    up = torch.randn(m, h)
    down = torch.randn(h, m)
    gate_bias = torch.randn(m)
    up_bias = torch.randn(m)
    down_bias = torch.randn(h)

    expert, _ = build_expert_from_dense(
        gate, up, down, lambda w: nn.Linear(w.shape[1], w.shape[0], bias=False).requires_grad_(False),
        gate_bias=gate_bias, up_bias=up_bias, down_bias=down_bias,
    )
    # The test builder is intentionally replaced with exact constant operators.
    # Install weights so the reference and built expert use the same tensors.
    with torch.no_grad():
        for module, weight in (
            (expert.gate_proj.operator, gate),
            (expert.up_proj.operator, up),
            (expert.down_proj.operator, down),
        ):
            module.weight.copy_(weight)
    x = torch.randn(3, h)
    expected = F.linear(
        F.silu(F.linear(x, gate, gate_bias)) * F.linear(x, up, up_bias),
        down, down_bias,
    )
    assert torch.allclose(expert(x), expected, atol=1e-5, rtol=1e-5)


def test_projection_dimension_mismatch_is_rejected():
    with torch.no_grad():
        gate = nn.Linear(8, 4, bias=False)
        up = nn.Linear(8, 5, bias=False)
        down = nn.Linear(4, 8, bias=False)
    try:
        SwiGLUExpert(gate, up, down)
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched gate/up dimensions were accepted")
