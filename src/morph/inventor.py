"""Evolutionary symbolic regression for discovering compact weight equations.

The inventor searches expression trees rather than a fixed catalogue of complete
equations. Numeric constants are optimized per candidate; structures are mutated
and recombined through an evolutionary population. Every accepted equation must
reduce held-out residual error. This is a research engine, not a guarantee that
arbitrary trained weights are compressible.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
import struct
import time
import zlib
from typing import Any

import torch
from torch import Tensor


Expr = tuple[Any, ...]
_UNARY = ("sin", "cos", "tanh", "abs", "square", "cube", "sqrtabs", "logabs", "expneg")
_BINARY = ("add", "sub", "mul", "div")


@dataclass(frozen=True)
class InventedEquation:
    expression: str
    structure: Expr
    constants: tuple[float, ...]
    scale: float
    bias: float
    train_r2: float
    validation_r2: float
    complexity: int

    def evaluate(self, coordinates: Tensor) -> Tensor:
        values = torch.tensor(self.constants, dtype=coordinates.dtype, device=coordinates.device)
        raw = _evaluate(self.structure, coordinates, values)
        return self.scale * raw + self.bias


@dataclass(frozen=True)
class InventorReport:
    shape: tuple[int, ...]
    equations: tuple[InventedEquation, ...]
    reconstruction: Tensor
    residual: Tensor
    equation_bytes: int
    residual_bytes: int
    residual_compressed_bytes: int
    original_bytes: int
    original_compressed_bytes: int
    represented_bytes: int
    represented_compressed_bytes: int
    relative_error: float
    train_seconds: float
    candidate_count: int
    validation_error: float

    @property
    def storage_ratio(self) -> float:
        return self.original_bytes / max(self.represented_bytes, 1)

    @property
    def storage_ratio_vs_zlib(self) -> float:
        return self.original_compressed_bytes / max(self.represented_compressed_bytes, 1)


def _count(node: Expr) -> int:
    return 1 + sum(_count(child) for child in node[1:] if isinstance(child, tuple))


def _constant_count(node: Expr) -> int:
    return int(node[0] == "c") + sum(
        _constant_count(child) for child in node[1:] if isinstance(child, tuple)
    )


def _evaluate(node: Expr, xy: Tensor, constants: Tensor) -> Tensor:
    op = node[0]
    if op == "x":
        return xy[:, 0]
    if op == "y":
        return xy[:, 1]
    if op == "c":
        return constants[node[1]].expand(xy.shape[0])
    if op in _UNARY:
        value = _evaluate(node[1], xy, constants)
        if op == "sin":
            return torch.sin(value)
        if op == "cos":
            return torch.cos(value)
        if op == "tanh":
            return torch.tanh(value)
        if op == "abs":
            return value.abs()
        if op == "square":
            return value.square()
        if op == "cube":
            return value.clamp(-20, 20).pow(3)
        if op == "sqrtabs":
            return torch.sqrt(value.abs() + 1e-8)
        if op == "logabs":
            return torch.log1p(value.abs())
        if op == "expneg":
            return torch.exp(-value.abs().clamp(max=20))
    left = _evaluate(node[1], xy, constants)
    right = _evaluate(node[2], xy, constants)
    if op == "add":
        return left + right
    if op == "sub":
        return left - right
    if op == "mul":
        return left * right
    if op == "div":
        return left / (right.abs() + 0.05)
    raise ValueError(f"unknown expression operation: {op}")


def _render(node: Expr, constants: tuple[float, ...]) -> str:
    op = node[0]
    if op == "x":
        return "x"
    if op == "y":
        return "y"
    if op == "c":
        return f"{constants[node[1]]:.5g}"
    if op in _UNARY:
        names = {"square": "sq", "cube": "cube", "sqrtabs": "sqrt|.|",
                 "logabs": "log1p|.|", "expneg": "exp(-|.|)"}
        return f"{names.get(op, op)}({_render(node[1], constants)})"
    symbols = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
    return f"({_render(node[1], constants)}{symbols[op]}{_render(node[2], constants)})"


def _new_constant(constants: list[float], rng: random.Random, value: float | None = None) -> Expr:
    constants.append(rng.uniform(-2.0, 2.0) if value is None else value)
    return ("c", len(constants) - 1)


def _random_expr(rng: random.Random, constants: list[float], depth: int) -> Expr:
    if depth <= 0 or rng.random() < 0.24:
        choice = rng.randrange(3)
        return ("x",) if choice == 0 else (("y",) if choice == 1 else _new_constant(constants, rng))
    if rng.random() < 0.48:
        op = rng.choice(_UNARY)
        return (op, _random_expr(rng, constants, depth - 1))
    op = rng.choice(_BINARY)
    return (op, _random_expr(rng, constants, depth - 1),
            _random_expr(rng, constants, depth - 1))


def _seed_population(rng: random.Random) -> list[tuple[Expr, list[float]]]:
    """Build a deliberately diverse seed bank before evolutionary search.

    The previous implementation returned periodic seeds first and callers
    truncated that list. With population_size=64 this silently excluded every
    cosine, separable, polynomial, and random candidate. That was a search
    coverage bug, not merely a weak hyperparameter choice.
    """
    population: list[tuple[Expr, list[float]]] = []

    def add(structure: Expr, constants: list[float]) -> None:
        population.append((structure, constants))

    frequencies = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0)
    phases = (-math.pi, -math.pi / 2, 0.0, math.pi / 2)
    for op in ("sin", "cos", "tanh"):
        for axis in ("x", "y"):
            for freq in frequencies:
                for phase in phases[:2]:
                    constants = [freq, phase]
                    inner = ("add", ("mul", ("c", 0), (axis,)), ("c", 1))
                    add((op, inner), constants)
        for a, b in ((1., 1.), (1., 2.), (2., 1.), (2., 2.),
                     (3., 1.), (1., 3.), (4., 2.), (2., 4.),
                     (8., 1.), (1., 8.), (16., 1.), (1., 16.),
                     (32., 1.), (1., 32.), (8., 8.), (16., 16.)):
            for phase in phases:
                constants = [a, b, phase]
                inner = ("add",
                         ("add", ("mul", ("c", 0), ("x",)),
                          ("mul", ("c", 1), ("y",))),
                         ("c", 2))
                add((op, inner), constants)

    # Separable periodic surfaces: these often express 2-D structure much
    # more compactly than a single oblique sinusoid.
    for opx in ("sin", "cos"):
        for opy in ("sin", "cos"):
            for a, b in ((1., 1.), (2., 1.), (1., 2.), (4., 4.),
                         (8., 1.), (1., 8.), (16., 2.), (2., 16.)):
                constants = [a, b, 0.0, 0.0]
                left = (opx, ("add", ("mul", ("c", 0), ("x",)), ("c", 2)))
                right = (opy, ("add", ("mul", ("c", 1), ("y",)), ("c", 3)))
                add(("mul", left, right), constants)

    # Low-complexity polynomial and mixed interactions.
    polynomial_terms = [
        ("x",), ("y",), ("mul", ("x",), ("y",)),
        ("square", ("x",)), ("square", ("y",)),
        ("mul", ("square", ("x",)), ("y",)),
        ("mul", ("x",), ("square", ("y",))),
        ("add", ("square", ("x",)), ("square", ("y",))),
        ("sub", ("square", ("x",)), ("square", ("y",))),
    ]
    for term in polynomial_terms:
        constants = []
        add(term, constants)

    for _ in range(256):
        constants = []
        add(_random_expr(rng, constants, 4), constants)

    # Shuffle here so small populations sample every family instead of taking
    # a biased prefix of one family.
    rng.shuffle(population)
    return population


def _mutate(parent: Expr, parent_constants: list[float], rng: random.Random) -> tuple[Expr, list[float]]:
    constants = list(parent_constants)

    def mutate(node: Expr, depth: int) -> Expr:
        if depth > 0 and rng.random() < 0.28:
            return _random_expr(rng, constants, rng.randint(0, 2))
        op = node[0]
        if op == "c":
            if rng.random() < 0.65:
                constants[node[1]] += rng.gauss(0.0, 0.7)
            return node
        if op in ("x", "y"):
            return node
        if op in _UNARY:
            return (op, mutate(node[1], depth + 1))
        return (op, mutate(node[1], depth + 1), mutate(node[2], depth + 1))

    candidate = mutate(parent, 0)
    if rng.random() < 0.25:
        candidate = _random_expr(rng, constants, 3)
    return candidate, constants


def _encode_node(node: Expr, output: bytearray) -> None:
    opcodes = {"x": 0, "y": 1, "c": 2, "add": 3, "sub": 4, "mul": 5,
               "div": 6, "sin": 7, "cos": 8, "tanh": 9, "abs": 10,
               "square": 11, "cube": 12, "sqrtabs": 13, "logabs": 14,
               "expneg": 15}
    output.append(opcodes[node[0]])
    if node[0] == "c":
        output.extend(struct.pack("<H", node[1]))
    else:
        for child in node[1:]:
            if isinstance(child, tuple):
                _encode_node(child, output)


def encode_equation(equation: InventedEquation) -> bytes:
    """Exact binary encoding used for equation storage accounting."""
    output = bytearray()
    _encode_node(equation.structure, output)
    output.extend(struct.pack("<H", len(equation.constants)))
    for value in equation.constants:
        output.extend(struct.pack("<d", value))
    output.extend(struct.pack("<dd", equation.scale, equation.bias))
    return bytes(output)


def _fit(
    structure: Expr,
    initial_constants: list[float],
    xy: Tensor,
    target: Tensor,
    train: Tensor,
    valid: Tensor,
    steps: int,
) -> tuple[InventedEquation, Tensor, float]:
    device, dtype = xy.device, xy.dtype
    c0 = torch.tensor(initial_constants, device=device, dtype=dtype)
    if c0.numel() == 0:
        c0 = torch.empty(0, device=device, dtype=dtype)
    c = torch.nn.Parameter(c0.clone())
    affine = torch.nn.Parameter(torch.tensor([1.0, 0.0], device=device, dtype=dtype))
    parameters = [affine] + ([c] if c.numel() else [])
    optimizer = torch.optim.Adam(parameters, lr=0.035)
    best_loss = float("inf")
    best_state: tuple[Tensor, Tensor] | None = None
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        raw = _evaluate(structure, xy[train], c)
        pred = affine[0] * raw + affine[1]
        loss = (pred - target[train]).square().mean()
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 10.0)
        optimizer.step()
        value = float(loss.detach())
        if value < best_loss:
            best_loss = value
            best_state = (c.detach().clone(), affine.detach().clone())
    if best_state is None:
        raise ValueError("candidate produced non-finite values")
    # Quasi-Newton refinement removes the slow tail of Adam's convergence,
    # which matters because tiny coefficient errors can leave a dense residual.
    refinement = torch.optim.LBFGS(
        parameters,
        lr=0.8,
        max_iter=25,
        tolerance_grad=1e-12,
        tolerance_change=1e-14,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        refinement.zero_grad(set_to_none=True)
        raw = _evaluate(structure, xy[train], c)
        loss = (affine[0] * raw + affine[1] - target[train]).square().mean()
        if torch.isfinite(loss):
            loss.backward()
        return loss

    try:
        refinement.step(closure)
        with torch.no_grad():
            refined_loss = float(
                (affine[0] * _evaluate(structure, xy[train], c) + affine[1]
                 - target[train]).square().mean()
            )
        if math.isfinite(refined_loss) and refined_loss < best_loss:
            best_state = (c.detach().clone(), affine.detach().clone())
    except (RuntimeError, ValueError):
        pass

    c_best, a_best = best_state
    raw_all = _evaluate(structure, xy, c_best)
    prediction = a_best[0] * raw_all + a_best[1]
    train_base = target[train].square().mean().clamp_min(1e-20)
    valid_base = target[valid].square().mean().clamp_min(1e-20)
    train_r2 = 1.0 - float((prediction[train] - target[train]).square().mean() / train_base)
    valid_r2 = 1.0 - float((prediction[valid] - target[valid]).square().mean() / valid_base)
    constants = tuple(float(v) for v in c_best)
    equation = InventedEquation(
        expression=f"{float(a_best[0]):.6g}*({_render(structure, constants)})+{float(a_best[1]):.6g}",
        structure=structure,
        constants=constants,
        scale=float(a_best[0]),
        bias=float(a_best[1]),
        train_r2=train_r2,
        validation_r2=valid_r2,
        complexity=_count(structure),
    )
    return equation, prediction.detach(), len(encode_equation(equation))


def _coordinate_grid(shape: tuple[int, int], dtype: torch.dtype) -> Tensor:
    rows = torch.linspace(-1.0, 1.0, shape[0], dtype=dtype)
    cols = torch.linspace(-1.0, 1.0, shape[1], dtype=dtype)
    yy, xx = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=1)


def invent_equations(
    weight: Tensor,
    *,
    max_equations: int = 8,
    population_size: int = 40,
    generations: int = 4,
    optimization_steps: int = 70,
    min_validation_r2: float = 0.02,
    max_relative_error: float = 0.05,
    seed: int = 1234,
) -> InventorReport:
    """Discover additive symbolic equations for a 2-D matrix.

    Coordinates are normalized to [-1, 1]. Candidates are evolved and their
    constants fitted on a deterministic training split. Acceptance is based
    on held-out residual reduction. Unexplained residual values are retained
    losslessly in the report; compression claims include that full residual.
    """
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("invent_equations expects a floating-point 2-D matrix")
    if max_equations < 1 or population_size < 8 or generations < 1:
        raise ValueError("max_equations/generations must be positive and population_size >= 8")
    started = time.perf_counter()
    source = weight.detach().to(device="cpu").contiguous()
    original = source.to(dtype=torch.float64)
    shape = tuple(original.shape)
    xy = _coordinate_grid(shape, torch.float64)
    target0 = original.reshape(-1)
    count = target0.numel()
    # Stable coordinate hash gives a spatially mixed holdout set.
    ids = torch.arange(count, dtype=torch.int64)
    hashed = (ids ^ (ids >> 16)) * 0x45D9F3B
    hashed = (hashed ^ (hashed >> 16)) * 0x45D9F3B
    hashed = hashed ^ (hashed >> 16)
    train = (hashed & 7) != 0
    valid = ~train
    residual = target0.clone()
    reconstruction = torch.zeros_like(target0)
    rng = random.Random(seed)
    equations: list[InventedEquation] = []
    candidate_count = 0
    equation_bytes = 0
    original_energy = float(target0.square().sum().clamp_min(1e-30))

    for _round in range(max_equations):
        population = _seed_population(rng)[:population_size]
        scored: list[tuple[float, InventedEquation, Tensor, int, Expr, list[float]]] = []
        for generation in range(generations):
            generation_scored = []
            for structure, constants in population[:population_size]:
                candidate_count += 1
                try:
                    equation, prediction, encoded_bytes = _fit(
                        structure, constants, xy, residual, train, valid, optimization_steps
                    )
                except (RuntimeError, ValueError, OverflowError):
                    continue
                # Require both training and held-out improvements. Penalize
                # expression complexity, but don't let a tiny formula beat a
                # materially better equation solely on byte count.
                if equation.validation_r2 <= min_validation_r2 or equation.train_r2 <= 0:
                    continue
                # Held-out fit is the primary objective; serialized size is a
                # modest MDL penalty rather than a ratio that can prefer a
                # noticeably worse fit just because it saves a few bytes.
                score = equation.validation_r2 - 1e-5 * encoded_bytes
                item = (score, equation, prediction, encoded_bytes, structure, list(equation.constants))
                generation_scored.append(item)
            generation_scored.sort(key=lambda item: item[0], reverse=True)
            if generation_scored:
                scored.extend(generation_scored[:8])
            parents = generation_scored[: max(2, min(8, len(generation_scored)))]
            if not parents:
                # A failed generation is not proof that the grammar is
                # exhausted. Restart with fresh structures and keep searching.
                if generation + 1 < generations:
                    population = []
                    for _ in range(population_size):
                        constants = []
                        population.append((_random_expr(rng, constants, 4), constants))
                    continue
                break
            next_population = []
            for parent in parents:
                next_population.append((parent[4], parent[5]))
                for _ in range(max(1, population_size // len(parents) - 1)):
                    next_population.append(_mutate(parent[4], parent[5], rng))
            population = next_population[:population_size]
        if not scored:
            break
        scored.sort(key=lambda item: item[0], reverse=True)
        accepted = None
        before = float(residual[valid].square().sum())
        for item in scored:
            _, equation, prediction, encoded_bytes, _, _ = item
            after = float((residual[valid] - prediction[valid]).square().sum())
            if after < before * (1.0 - min_validation_r2):
                accepted = item
                break
        if accepted is None:
            break
        _, equation, prediction, encoded_bytes, _, _ = accepted
        # The stored equation is evaluated in the source dtype. Round its
        # contribution before forming the residual so residual bytes measure
        # the representation that will actually be decoded at inference.
        prediction = prediction.to(dtype=weight.dtype).to(dtype=torch.float64)
        residual -= prediction
        reconstruction += prediction
        equations.append(equation)
        equation_bytes += encoded_bytes + 4  # uint32 record length
        # Stop if held-out residual is already within requested relative error.
        validation_relative = math.sqrt(float(residual[valid].square().sum()) /
                                        max(float(target0[valid].square().sum()), 1e-30))
        if validation_relative <= max_relative_error:
            break

    # Residual is serialized losslessly in source dtype. This is deliberately
    # conservative: no hidden quantization and no false sparse-residual win.
    source_element_bytes = weight.element_size()
    residual_cast = residual.to(dtype=weight.dtype)
    decoded_residual = residual_cast.to(dtype=torch.float64)
    residual_bytes = residual_cast.numel() * source_element_bytes
    residual_compressed_bytes = len(zlib.compress(bytes(residual_cast.contiguous().untyped_storage()), level=9))
    original_compressed_bytes = len(zlib.compress(bytes(source.untyped_storage()), level=9))
    equation_bytes += 4  # uint32 equation-count header
    represented_bytes = equation_bytes + residual_bytes
    represented_compressed_bytes = equation_bytes + residual_compressed_bytes
    relative_error = float(torch.linalg.vector_norm((reconstruction + decoded_residual).reshape(shape) - original) /
                           torch.linalg.vector_norm(original).clamp_min(1e-30))
    validation_error = math.sqrt(float(decoded_residual[valid].square().sum()) /
                                 max(float(target0[valid].square().sum()), 1e-30))
    return InventorReport(
        shape=shape,
        equations=tuple(equations),
        reconstruction=reconstruction.reshape(shape),
        residual=residual_cast.reshape(shape),
        equation_bytes=equation_bytes,
        residual_bytes=residual_bytes,
        residual_compressed_bytes=residual_compressed_bytes,
        original_bytes=weight.numel() * source_element_bytes,
        original_compressed_bytes=original_compressed_bytes,
        represented_bytes=represented_bytes,
        represented_compressed_bytes=represented_compressed_bytes,
        relative_error=relative_error,
        train_seconds=time.perf_counter() - started,
        candidate_count=candidate_count,
        validation_error=validation_error,
    )


def decode_equation(payload: bytes) -> InventedEquation:
    """Decode the exact prefix-bytecode emitted by encode_equation."""
    names = {
        0: "x", 1: "y", 2: "c", 3: "add", 4: "sub", 5: "mul", 6: "div",
        7: "sin", 8: "cos", 9: "tanh", 10: "abs", 11: "square", 12: "cube",
        13: "sqrtabs", 14: "logabs", 15: "expneg",
    }
    unary = set(_UNARY)
    binary = set(_BINARY)

    def read_node(offset: int) -> tuple[Expr, int]:
        if offset >= len(payload):
            raise ValueError("truncated equation bytecode")
        opcode = payload[offset]
        offset += 1
        if opcode not in names:
            raise ValueError(f"unknown equation opcode: {opcode}")
        op = names[opcode]
        if op == "c":
            if offset + 2 > len(payload):
                raise ValueError("truncated equation constant reference")
            index = struct.unpack_from("<H", payload, offset)[0]
            return ("c", index), offset + 2
        if op in ("x", "y"):
            return (op,), offset
        if op in unary:
            child, offset = read_node(offset)
            return (op, child), offset
        if op in binary:
            left, offset = read_node(offset)
            right, offset = read_node(offset)
            return (op, left, right), offset
        raise ValueError(f"invalid equation opcode: {opcode}")

    structure, offset = read_node(0)
    if offset + 2 > len(payload):
        raise ValueError("truncated equation constant count")
    constant_count = struct.unpack_from("<H", payload, offset)[0]
    offset += 2
    constants_size = constant_count * 8
    if offset + constants_size + 16 != len(payload):
        raise ValueError("equation payload length does not match its header")
    constants = struct.unpack_from(f"<{constant_count}d", payload, offset) if constant_count else ()
    offset += constants_size
    scale, bias = struct.unpack_from("<dd", payload, offset)
    constant_tuple = tuple(float(value) for value in constants)
    return InventedEquation(
        expression=f"{scale:.6g}*({_render(structure, constant_tuple)})+{bias:.6g}",
        structure=structure,
        constants=constant_tuple,
        scale=scale,
        bias=bias,
        train_r2=0.0,
        validation_r2=0.0,
        complexity=_count(structure),
    )
