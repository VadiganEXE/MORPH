"""MORPH: equation discovery and representations for neural weight tensors."""
from .equations import Equation, EquationCoverLinear, EquationCoverReport, fit_equation_cover
from .inventor import InventedEquation, InventorReport, invent_equations
from .low_rank import LowRankReport, LowRankResidualLinear, fit_low_rank_residual
from .hybrid import HybridReport, decode_hybrid, fit_svd_equation_sparse
from .masked import MaskedReport, decode_masked, fit_masked_svd_equation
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
    "InventedEquation",
    "InventorReport",
    "invent_equations",
    "LowRankReport",
    "LowRankResidualLinear",
    "fit_low_rank_residual",
    "HybridReport",
    "decode_hybrid",
    "fit_svd_equation_sparse",
    "MaskedReport",
    "decode_masked",
    "fit_masked_svd_equation",
    "QWEN4_35B_A3B",
    "Qwen4MoESpec",
    "SwiGLUExpert",
    "ExpertRepresentationReport",
    "make_expert_representation",
    "build_expert_from_dense",
]
