"""Coordinate-equation representations for matrices and 3-D weight blocks.

These are explicit polynomial-basis candidates, not claims that arbitrary
neural-network weights are compressible. Both inference paths contract the
stored basis coefficients directly and never materialize the dense weights.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


def _normalized_axis(n: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
    if n < 1:
        raise ValueError("axis dimensions must be positive")
    if n == 1:
        return torch.zeros(1, device=device, dtype=dtype)
    return torch.linspace(-1.0, 1.0, n, device=device, dtype=dtype)


def _chebyshev(x: Tensor, degree: int) -> Tensor:
    if degree < 0:
        raise ValueError("polynomial degrees must be non-negative")
    cols = [torch.ones_like(x)]
    if degree >= 1:
        cols.append(x)
    for _ in range(2, degree + 1):
        cols.append(2 * x * cols[-1] - cols[-2])
    return torch.stack(cols, dim=-1)


def _axis_bases(n: int, degree: int, *, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    x = _normalized_axis(n, device=device, dtype=dtype)
    linear = torch.stack(((1 - x) * 0.5, (1 + x) * 0.5), dim=-1)
    interior = (1 - x.square()).unsqueeze(-1) * _chebyshev(x, degree)
    return linear, interior


@dataclass(frozen=True)
class CoordinateReport:
    original_parameters: int
    representation_parameters: int
    relative_frobenius_error: float
    parameter_ratio: float
    exact_reconstruction: bool
    feature_count: int
    decomposition_seconds: float = 0.0


class EquationTableLinear(nn.Module):
    """2-D equation table: W[o,i] = Phi_o[o] C Phi_i[i]^T.

    Forward evaluates the coordinate representation as three contractions;
    the dense weight matrix is not constructed.
    """

    def __init__(self, phi_out: Tensor, coefficients: Tensor, phi_in: Tensor, bias: Tensor | None = None):
        super().__init__()
        if phi_out.ndim != 2 or phi_in.ndim != 2 or coefficients.shape != (phi_out.shape[1], phi_in.shape[1]):
            raise ValueError("incompatible coordinate basis or coefficient shapes")
        self.register_buffer("phi_out", phi_out.contiguous())
        self.register_buffer("coefficients", coefficients.contiguous())
        self.register_buffer("phi_in", phi_in.contiguous())
        if bias is None:
            self.register_parameter("bias", None)
        else:
            if bias.shape != (phi_out.shape[0],):
                raise ValueError("bias must have one value per output coordinate")
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)

    @property
    def in_features(self) -> int:
        return self.phi_in.shape[0]

    @property
    def out_features(self) -> int:
        return self.phi_out.shape[0]

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected last dimension {self.in_features}, got {x.shape[-1]}")
        y = (x @ self.phi_in) @ self.coefficients.T @ self.phi_out.T
        return y if self.bias is None else y + self.bias

    def dense_weight(self) -> Tensor:
        """Materialize only for validation/export; not used by forward."""
        return self.phi_out @ self.coefficients @ self.phi_in.T


def decompose_equation_table(
    weight: Tensor, *, degree_out: int, degree_in: int, bias: Tensor | None = None
) -> tuple[EquationTableLinear, CoordinateReport]:
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("weight must be a floating-point 2-D tensor")
    if degree_out < 0 or degree_in < 0:
        raise ValueError("degrees must be non-negative")
    work = weight.detach().to(device="cpu", dtype=torch.float64)
    phi_out = _chebyshev(_normalized_axis(work.shape[0], device=work.device, dtype=work.dtype), degree_out)
    phi_in = _chebyshev(_normalized_axis(work.shape[1], device=work.device, dtype=work.dtype), degree_in)
    coefficients = torch.linalg.pinv(phi_out) @ work @ torch.linalg.pinv(phi_in).T
    phi_out = phi_out.to(device=weight.device, dtype=weight.dtype)
    phi_in = phi_in.to(device=weight.device, dtype=weight.dtype)
    coefficients = coefficients.to(device=weight.device, dtype=weight.dtype)
    layer = EquationTableLinear(phi_out, coefficients, phi_in, bias=bias)
    reconstructed = layer.dense_weight().detach().to(device="cpu", dtype=torch.float64)
    error = float(torch.linalg.vector_norm(work - reconstructed) / torch.linalg.vector_norm(work).clamp_min(1e-30))
    count = phi_out.numel() + phi_in.numel() + coefficients.numel()
    original = weight.numel()
    if bias is not None:
        count += bias.numel()
        original += bias.numel()
    return layer, CoordinateReport(original, count, error, original / max(count, 1), error <= 1e-10, coefficients.numel())


class EquationCubeLinear(nn.Module):
    """3-D cube: 8 corners, 12 edge equations, 6 face interiors, volume interior.

    Tensor axes are [out_features, input_y, input_w]. Forward contracts an
    input [.., input_y, input_w] directly through the coordinate basis.
    """

    def __init__(self, bases: tuple[tuple[Tensor, Tensor], ...], coeffs: dict[str, Tensor], bias: Tensor | None = None):
        super().__init__()
        for name, value in zip(("lx", "qx", "ly", "qy", "lw", "qw"), (bases[0][0], bases[0][1], bases[1][0], bases[1][1], bases[2][0], bases[2][1])):
            self.register_buffer(name, value.contiguous())
        expected = {
            "corners": (2, 2, 2),
            "edge_x": (2, 2, self.qx.shape[1]),
            "edge_y": (2, 2, self.qy.shape[1]),
            "edge_w": (2, 2, self.qw.shape[1]),
            "face_x": (2, self.qy.shape[1], self.qw.shape[1]),
            "face_y": (2, self.qx.shape[1], self.qw.shape[1]),
            "face_w": (2, self.qx.shape[1], self.qy.shape[1]),
            "volume": (self.qx.shape[1], self.qy.shape[1], self.qw.shape[1]),
        }
        for name, shape in expected.items():
            if name not in coeffs or tuple(coeffs[name].shape) != shape:
                raise ValueError(f"{name} coefficients must have shape {shape}")
            self.register_buffer(name, coeffs[name].contiguous())
        if bias is None:
            self.register_parameter("bias", None)
        else:
            if bias.shape != (self.lx.shape[0],):
                raise ValueError("bias must have one value per output coordinate")
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)

    @property
    def cube_shape(self) -> tuple[int, int, int]:
        return self.lx.shape[0], self.ly.shape[0], self.lw.shape[0]

    def _terms(self, x: Tensor) -> Tensor:
        if x.shape[-2:] != (self.ly.shape[0], self.lw.shape[0]):
            raise ValueError(f"expected input tail {(self.ly.shape[0], self.lw.shape[0])}, got {tuple(x.shape[-2:])}")
        y = torch.zeros(*x.shape[:-2], self.lx.shape[0], device=x.device, dtype=x.dtype)

        # Corners and four X-directed edges share the two side-coordinate contractions.
        corner_contract = torch.einsum("...ij,is,jt->...st", x, self.ly, self.lw)
        y = y + torch.einsum("...st,qst,oq->...o", corner_contract, self.corners, self.lx)
        y = y + torch.einsum("...st,stm,om->...o", corner_contract, self.edge_x, self.qx)

        y_edge_contract = torch.einsum("...ij,im,jt->...mt", x, self.qy, self.lw)
        y = y + torch.einsum("...mt,stm,os->...o", y_edge_contract, self.edge_y, self.lx)

        w_edge_contract = torch.einsum("...ij,is,jm->...sm", x, self.ly, self.qw)
        y = y + torch.einsum("...sm,asm,oa->...o", w_edge_contract, self.edge_w, self.lx)

        # Six face-interior groups vanish on their own face boundaries.
        face_x_contract = torch.einsum("...ij,im,jn->...mn", x, self.qy, self.qw)
        y = y + torch.einsum("...mn,smn,os->...o", face_x_contract, self.face_x, self.lx)

        y_face_contract = torch.einsum("...ij,is,jb->...sb", x, self.ly, self.qw)
        y = y + torch.einsum("...sb,sab,oa->...o", y_face_contract, self.face_y, self.qx)

        w_face_contract = torch.einsum("...ij,ib,js->...bs", x, self.qy, self.lw)
        y = y + torch.einsum("...bs,sab,oa->...o", w_face_contract, self.face_w, self.qx)

        volume_contract = torch.einsum("...ij,im,jn->...mn", x, self.qy, self.qw)
        y = y + torch.einsum("...mn,amn,oa->...o", volume_contract, self.volume, self.qx)
        return y

    def forward(self, x: Tensor) -> Tensor:
        y = self._terms(x)
        return y if self.bias is None else y + self.bias

    def dense_cube(self) -> Tensor:
        """Materialize [out, input_y, input_w] only for validation/export."""
        bx = torch.cat((self.lx, self.qx), dim=1)
        by = torch.cat((self.ly, self.qy), dim=1)
        bw = torch.cat((self.lw, self.qw), dim=1)
        qx, qy, qw = self.qx.shape[1], self.qy.shape[1], self.qw.shape[1]
        coeff = torch.empty(
            2 + qx, 2 + qy, 2 + qw, device=bx.device, dtype=bx.dtype
        )
        coeff[:2, :2, :2] = self.corners
        coeff[2:, :2, :2] = self.edge_x.permute(2, 0, 1)
        coeff[:2, 2:, :2] = self.edge_y.permute(0, 2, 1)
        coeff[:2, :2, 2:] = self.edge_w
        coeff[:2, 2:, 2:] = self.face_x
        coeff[2:, :2, 2:] = self.face_y.permute(1, 0, 2)
        coeff[2:, 2:, :2] = self.face_w.permute(1, 2, 0)
        coeff[2:, 2:, 2:] = self.volume
        return torch.einsum("ia,jb,kc,abc->ijk", bx, by, bw, coeff)


def _split_cube_coefficients(coefficients: Tensor, qx: int, qy: int, qw: int) -> dict[str, Tensor]:
    """Split a tensor-product coefficient cube into hierarchical boundary groups."""
    return {
        "corners": coefficients[:2, :2, :2].contiguous(),
        "edge_x": coefficients[2:, :2, :2].permute(1, 2, 0).contiguous(),
        "edge_y": coefficients[:2, 2:, :2].permute(0, 2, 1).contiguous(),
        "edge_w": coefficients[:2, :2, 2:].contiguous(),
        "face_x": coefficients[:2, 2:, 2:].contiguous(),
        "face_y": coefficients[2:, :2, 2:].permute(1, 0, 2).contiguous(),
        "face_w": coefficients[2:, 2:, :2].permute(2, 0, 1).contiguous(),
        "volume": coefficients[2:, 2:, 2:].contiguous(),
    }


def decompose_equation_cube(
    cube: Tensor, *, degree_x: int, degree_y: int, degree_w: int, bias: Tensor | None = None
) -> tuple[EquationCubeLinear, CoordinateReport]:
    """Fit a 3-D equation cube using separable axis projections.

    Unlike the original implementation, this never constructs the enormous
    (nx*ny*nw)-by-feature_count design matrix or computes its pseudoinverse.
    It projects along each axis independently, reducing fitting storage from
    O(nx*ny*nw*features) to O(nx*ny*nw + sum(axis_basis^2)).
    """
    if cube.ndim != 3 or not cube.is_floating_point():
        raise ValueError("cube must be a floating-point 3-D tensor [out, input_y, input_w]")
    degrees = (degree_x, degree_y, degree_w)
    if min(degrees) < 0:
        raise ValueError("degrees must be non-negative")
    if bias is not None and (bias.ndim != 1 or bias.numel() != cube.shape[0]):
        raise ValueError("bias must have one value per output coordinate")

    import time
    started = time.perf_counter()
    work = cube.detach().to(device="cpu", dtype=torch.float64)
    bases = tuple(
        _axis_bases(n, degree, device=work.device, dtype=work.dtype)
        for n, degree in zip(work.shape, degrees)
    )
    # Each axis basis is [endpoint_0, endpoint_1, interior_0, ...].
    full_bases = tuple(torch.cat(pair, dim=1) for pair in bases)
    pinvs = tuple(torch.linalg.pinv(axis) for axis in full_bases)
    # Separable least-squares projection: apply one small pseudoinverse per axis.
    projected = torch.einsum("ai,ijk->ajk", pinvs[0], work)
    projected = torch.einsum("bj,ajk->abk", pinvs[1], projected)
    coefficients = torch.einsum("ck,abk->abc", pinvs[2], projected)

    qx, qy, qw = (pair[1].shape[1] for pair in bases)
    coeffs = _split_cube_coefficients(coefficients, qx, qy, qw)
    device, dtype = cube.device, cube.dtype
    bases_device = tuple(
        (linear.to(device=device, dtype=dtype), interior.to(device=device, dtype=dtype))
        for linear, interior in bases
    )
    coeffs_device = {name: value.to(device=device, dtype=dtype) for name, value in coeffs.items()}
    layer = EquationCubeLinear(bases_device, coeffs_device, bias=bias)

    # Validation reconstruction is deliberately outside the inference path.
    reconstructed = layer.dense_cube().detach().to(device="cpu", dtype=torch.float64)
    error = float(
        torch.linalg.vector_norm(work - reconstructed)
        / torch.linalg.vector_norm(work).clamp_min(1e-30)
    )
    basis_parameters = sum(axis.numel() for pair in bases for axis in pair)
    count = sum(value.numel() for value in coeffs.values()) + basis_parameters
    original = cube.numel()
    if bias is not None:
        count += bias.numel()
        original += bias.numel()
    elapsed = time.perf_counter() - started
    return layer, CoordinateReport(
        original, count, error, original / max(count, 1), error <= 1e-10,
        coefficients.numel(), elapsed
    )
