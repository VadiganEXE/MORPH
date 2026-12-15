"""MORPH: greedy equation-cover representations for neural weight tensors."""
from .equations import Equation, EquationCoverLinear, EquationCoverReport, fit_equation_cover
from .moe import (
    QWEN4_35B_A3B,
    Qwen4MoESpec,
    SwiGLUExpert,
    ExpertRepresentationReport,
    make_expert_representation,
    build_expert_from_dense,
)

__all__ = [
    "Equation",
    "EquationCoverLinear",
    "EquationCoverReport",
    "fit_equation_cover",
    "QWEN4_35B_A3B",
    "Qwen4MoESpec",
    "SwiGLUExpert",
    "ExpertRepresentationReport",
    "make_expert_representation",
    "build_expert_from_dense",
]
