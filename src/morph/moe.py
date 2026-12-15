"""Expert-granular direct execution for gated Mixture-of-Experts blocks.

An expert is kept as one logical block, but its three linear projections are
represented independently so the original gated-MLP operation is preserved:
    down(silu(gate(x)) * up(x))
The router remains outside this module and selects which expert instances run.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Qwen4MoESpec:
    hidden_size: int = 2048
    intermediate_size: int = 512
    num_layers: int = 40
    experts_per_layer: int = 256
    experts_per_token: int = 8

    @property
    def parameters_per_expert(self) -> int:
        h, m = self.hidden_size, self.intermediate_size
        return 3 * h * m

    def bytes_per_expert(self, dtype: torch.dtype = torch.float16) -> int:
        return self.parameters_per_expert * torch.empty((), dtype=dtype).element_size()

    @property
    def total_routed_experts(self) -> int:
        return self.num_layers * self.experts_per_layer

    def total_expert_bytes(self, dtype: torch.dtype = torch.float16) -> int:
        return self.total_routed_experts * self.bytes_per_expert(dtype)


QWEN4_35B_A3B = Qwen4MoESpec()


class SwiGLUExpert(nn.Module):
    """One complete gated expert whose projections can be dense or MORPH-backed.

    Each projection must implement the usual nn.Module call contract and expose
    in_features/out_features. This makes it possible to mix equation stages and
    residual implementations without modifying the MoE router.
    """

    def __init__(
        self,
        gate_proj: nn.Module,
        up_proj: nn.Module,
        down_proj: nn.Module,
    ) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj

        gate_in = getattr(gate_proj, "in_features", None)
        gate_out = getattr(gate_proj, "out_features", None)
        up_in = getattr(up_proj, "in_features", None)
        up_out = getattr(up_proj, "out_features", None)
        down_in = getattr(down_proj, "in_features", None)
        down_out = getattr(down_proj, "out_features", None)
        if None in (gate_in, gate_out, up_in, up_out, down_in, down_out):
            raise TypeError("all projections must expose in_features and out_features")
        if gate_in != up_in or gate_out != up_out or down_in != gate_out:
            raise ValueError("incompatible gated-expert projection dimensions")

        self.in_features = gate_in
        self.intermediate_size = gate_out
        self.out_features = down_out

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"expected last dimension {self.in_features}, got {x.shape[-1]}"
            )
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        return self.down_proj(F.silu(gate) * up)


@dataclass(frozen=True)
class ExpertRepresentationReport:
    original_parameters: int
    represented_parameters: int
    original_bytes: int
    represented_bytes: int
    gate_parameters: int
    up_parameters: int
    down_parameters: int

    @property
    def storage_ratio(self) -> float:
        return self.original_bytes / max(self.represented_bytes, 1)

    @property
    def bytes_saved(self) -> int:
        return self.original_bytes - self.represented_bytes


def _module_storage_bytes(module: nn.Module) -> int:
    # Count unique tensor storage once, including non-persistent buffers.
    seen: set[tuple[int, int, int]] = set()
    total = 0
    tensors = list(module.parameters()) + list(module.buffers())
    for tensor in tensors:
        if tensor is None:
            continue
        storage = tensor.untyped_storage()
        key = (storage.data_ptr(), storage.nbytes(), tensor.storage_offset())
        if key not in seen:
            seen.add(key)
            total += storage.nbytes()
    return total


def _module_parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def make_expert_representation(
    gate_proj: nn.Module,
    up_proj: nn.Module,
    down_proj: nn.Module,
    *,
    original_dtype: torch.dtype | None = None,
) -> tuple[SwiGLUExpert, ExpertRepresentationReport]:
    """Package three already-built projection operators as one expert block.

    Pass MORPH equation-plus-residual modules here. This function deliberately
    does not fit or invent a decomposition: fitting policy is selected by the
    caller and must be evaluated separately for each projection.
    """
    expert = SwiGLUExpert(gate_proj, up_proj, down_proj)
    modules = (gate_proj, up_proj, down_proj)
    represented_bytes = sum(_module_storage_bytes(module) for module in modules)
    represented_parameters = sum(_module_parameter_count(module) for module in modules)

    if original_dtype is None:
        tensors = [
            tensor for module in modules
            for tensor in list(module.parameters()) + list(module.buffers())
            if tensor is not None and tensor.is_floating_point()
        ]
        original_dtype = tensors[0].dtype if tensors else torch.float16

    element_size = torch.empty((), dtype=original_dtype).element_size()
    original_parameters = (
        expert.in_features * expert.intermediate_size * 2
        + expert.intermediate_size * expert.out_features
    )
    original_bytes = original_parameters * element_size
    report = ExpertRepresentationReport(
        original_parameters=original_parameters,
        represented_parameters=represented_parameters,
        original_bytes=original_bytes,
        represented_bytes=represented_bytes,
        gate_parameters=_module_parameter_count(gate_proj),
        up_parameters=_module_parameter_count(up_proj),
        down_parameters=_module_parameter_count(down_proj),
    )
    return expert, report


def build_expert_from_dense(
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    projection_builder: Callable[[Tensor], nn.Module],
    *,
    gate_bias: Tensor | None = None,
    up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
) -> tuple[SwiGLUExpert, ExpertRepresentationReport]:
    """Build a complete expert using a caller-supplied projection decomposer.

    Weight orientation follows PyTorch Linear: [out_features, in_features].
    The builder is called independently for gate, up, and down. If biases exist,
    they are applied after each represented projection, matching nn.Linear.
    """
    expected = (
        (gate_weight, up_weight, "gate/up"),
        (down_weight, down_weight, "down"),
    )
    if gate_weight.ndim != 2 or up_weight.ndim != 2 or down_weight.ndim != 2:
        raise ValueError("expert weights must be rank-2 matrices")
    if gate_weight.shape != up_weight.shape:
        raise ValueError("gate and up weights must have identical shapes")
    if down_weight.shape[1] != gate_weight.shape[0]:
        raise ValueError("down input width must equal gate/up output width")

    def with_bias(weight: Tensor, bias: Tensor | None) -> nn.Module:
        operator = projection_builder(weight)
        if bias is None:
            return operator
        if bias.shape != (weight.shape[0],):
            raise ValueError("projection bias has an invalid shape")
        return _BiasAfter(operator, bias)

    expert, report = make_expert_representation(
        with_bias(gate_weight, gate_bias),
        with_bias(up_weight, up_bias),
        with_bias(down_weight, down_bias),
        original_dtype=gate_weight.dtype,
    )
    return expert, report


class _BiasAfter(nn.Module):
    def __init__(self, operator: nn.Module, bias: Tensor) -> None:
        super().__init__()
        self.operator = operator
        self.register_buffer("bias", bias.detach().contiguous())
        self.in_features = operator.in_features
        self.out_features = operator.out_features

    def forward(self, x: Tensor) -> Tensor:
        return self.operator(x) + self.bias
