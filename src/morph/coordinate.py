"""Coordinate-equation representations for matrices and 3-D weight blocks.

These are explicit polynomial-basis candidates, not claims that arbitrary
neural-network weights are compressible. Both inference paths contract the
stored basis coefficients directly and never materialize the dense weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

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
        nx, ny, nw = self.cube_shape
        eye = torch.eye(ny * nw, device=self.lx.device, dtype=self.lx.dtype).reshape(ny * nw, ny, nw)
        return self._terms(eye).T.reshape(nx, ny, nw)


def _cube_design(shape: tuple[int, int, int], degrees: tuple[int, int, int]):
    nx, ny, nw = shape
    dx, dy, dw = degrees
    device, dtype = torch.device("cpu"), torch.float64
    bx = _axis_bases(nx, dx, device=device, dtype=dtype)
    by = _axis_bases(ny, dy, device=device, dtype=dtype)
    bw = _axis_bases(nw, dw, device=device, dtype=dtype)
    lx, qx = bx
    ly, qy = by
    lw, qw = bw
    columns: list[Tensor] = []
    slices: dict[str, slice] = {}

    def add(name: str, values: list[Tensor]) -> None:
        start = sum(c.shape[1] for c in columns)
        block = torch.stack(values, dim=1)
        columns.append(block)
        slices[name] = slice(start, start + block.shape[1])

    for sx, sy, sw in product(range(2), repeat=3):
        add(f"corner_{sx}{sy}{sw}", [(lx[:, sx, None, None] * ly[None, :, sy, None] * lw[None, None, :, sw]).reshape(-1)])
    slices["corners"] = slice(0, 8)

    offset = 8
    def group(name: str, count: int) -> None:
        nonlocal offset
        slices[name] = slice(offset, offset + count)
        offset += count

    for sy, sw in product(range(2), repeat=2):
        add(f"edge_x_{sy}{sw}", [(qx[:, a, None, None] * ly[None, :, sy, None] * lw[None, None, :, sw]).reshape(-1) for a in range(qx.shape[1])])
    group("edge_x", 4 * qx.shape[1])

    for sx, sw in product(range(2), repeat=2):
        add(f"edge_y_{sx}{sw}", [(lx[:, sx, None, None] * qy[None, :, a, None] * lw[None, None, :, sw]).reshape(-1) for a in range(qy.shape[1])])
    group("edge_y", 4 * qy.shape[1])

    for sx, sy in product(range(2), repeat=2):
        add(f"edge_w_{sx}{sy}", [(lx[:, sx, None, None] * ly[None, :, sy, None] * qw[None, None, :, a]).reshape(-1) for a in range(qw.shape[1])])
    group("edge_w", 4 * qw.shape[1])

    for sx in range(2):
        add(f"face_x_{sx}", [(lx[:, sx, None, None] * qy[None, :, a, None] * qw[None, None, :, b]).reshape(-1) for a in range(qy.shape[1]) for b in range(qw.shape[1])])
    group("face_x", 2 * qy.shape[1] * qw.shape[1])

    for sy in range(2):
        add(f"face_y_{sy}", [(qx[:, a, None, None] * ly[None, :, sy, None] * qw[None, None, :, b]).reshape(-1) for a in range(qx.shape[1]) for b in range(qw.shape[1])])
    group("face_y", 2 * qx.shape[1] * qw.shape[1])

    for sw in range(2):
        add(f"face_w_{sw}", [(qx[:, a, None, None] * qy[None, :, b, None] * lw[None, None, :, sw]).reshape(-1) for a in range(qx.shape[1]) for b in range(qy.shape[1])])
    group("face_w", 2 * qx.shape[1] * qy.shape[1])

    add("volume", [(qx[:, a, None, None] * qy[None, :, b, None] * qw[None, None, :, c]).reshape(-1) for a in range(qx.shape[1]) for b in range(qy.shape[1]) for c in range(qw.shape[1])])
    group("volume", qx.shape[1] * qy.shape[1] * qw.shape[1])

    design = torch.cat(columns, dim=1)
    if offset != design.shape[1]:
        raise RuntimeError("internal cube feature indexing mismatch")
    return design, (bx, by, bw), slices


def decompose_equation_cube(
    cube: Tensor, *, degree_x: int, degree_y: int, degree_w: int, bias: Tensor | None = None
) -> tuple[EquationCubeLinear, CoordinateReport]:
    """Fit the 8-corner/12-edge/6-face/interior equation cube to a 3-D tensor."""
    if cube.ndim != 3 or not cube.is_floating_point():
        raise ValueError("cube must be a floating-point 3-D tensor [out, input_y, input_w]")
    degrees = (degree_x, degree_y, degree_w)
    if min(degrees) < 0:
        raise ValueError("degrees must be non-negative")
    work = cube.detach().to(device="cpu", dtype=torch.float64)
    design, bases, slices = _cube_design(tuple(work.shape), degrees)
    solution = (torch.linalg.pinv(design) @ work.reshape(-1, 1))[:, 0]
    qx, qy, qw = bases[0][1], bases[1][1], bases[2][1]
    coeffs = {
        "corners": solution[slices["corners"]].reshape(2, 2, 2),
        "edge_x": solution[slices["edge_x"]].reshape(2, 2, qx.shape[1]),
        "edge_y": solution[slices["edge_y"]].reshape(2, 2, qy.shape[1]),
        "edge_w": solution[slices["edge_w"]].reshape(2, 2, qw.shape[1]),
        "face_x": solution[slices["face_x"]].reshape(2, qy.shape[1], qw.shape[1]),
        "face_y": solution[slices["face_y"]].reshape(2, qx.shape[1], qw.shape[1]),
        "face_w": solution[slices["face_w"]].reshape(2, qx.shape[1], qy.shape[1]),
        "volume": solution[slices["volume"]].reshape(qx.shape[1], qy.shape[1], qw.shape[1]),
    }
    device, dtype = cube.device, cube.dtype
    bases_device = tuple((a.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype)) for a, b in bases)
    coeffs_device = {name: value.to(device=device, dtype=dtype) for name, value in coeffs.items()}
    layer = EquationCubeLinear(bases_device, coeffs_device, bias=bias)
    reconstructed = layer.dense_cube().detach().to(device="cpu", dtype=torch.float64)
    error = float(torch.linalg.vector_norm(work - reconstructed) / torch.linalg.vector_norm(work).clamp_min(1e-30))
    basis_parameters = sum(axis.numel() for pair in bases for axis in pair)
    count = sum(value.numel() for value in coeffs.values()) + basis_parameters
    original = cube.numel()
    if bias is not None:
        count += bias.numel()
        original += bias.numel()
    return layer, CoordinateReport(original, count, error, original / max(count, 1), error <= 1e-10, design.shape[1])
