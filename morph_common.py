"""MORPH v2 — shared foundations: MXFP4 (E2M1 + E8M0), streaming safetensors
access, varint/bit-buffer IO, and config loading.

Everything in this module is exact (integer or power-of-two) so quantize ->
dequantize round-trips are bit-exact by construction, except the weights
themselves which the codec layer verifies.
"""
from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

# ---------------------------------------------------------------- config ----

# Repo root = this module's directory; works from any checkout location.
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CFG = os.path.join(REPO_ROOT, "config.yaml")


def load_config(path: str = DEFAULT_CFG) -> dict:
    import yaml

    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    return cfg


# ------------------------------------------------------------ E2M1 codes ----
# 4-bit code -> value: 1 sign bit, 2 exp bits (bias 1), 1 mantissa bit.
# values: [0, .5, 1, 1.5, 2, 3, 4, 6] with sign bit giving the negatives.
E2M1_VALUES = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float64,
)
E2M1_POSITIVE = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)

BLOCK = 32  # MXFP4: one E8M0 scale per 32-element block


def e8m0_from_scale(s: float) -> int:
    """Nearest power-of-two E8M0 exponent for a positive scale.

    E8M0: value = 2**(e-127); e in [0,254]. We round to nearest log2 (ties
    away from zero in exponent space = exact midpoint between powers of two,
    which never happens for finite inputs since log2(amax/6) is never
    exactly k+0.5 for our amax inputs... in fact it can be, so we define:
    round-half-up on the exponent. Deterministic and exact.
    """
    e = math.floor(math.log2(s)) if s > 0 else -127
    # choose the power of two closest to s (ties -> larger)
    if s > 0:
        lo = 2.0 ** e
        hi = 2.0 ** (e + 1)
        if s > math.sqrt(lo * hi):  # geometric midpoint == arithmetic in log2
            e += 1
    return max(0, min(254, e + 127))


def e8m0_to_scale(exp: int) -> float:
    return 2.0 ** (exp - 127)


# boundaries between consecutive grid points (midpoints, ties -> larger)
_GRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
_BOUNDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float64)


def quantize_mxfp4(w: np.ndarray, block: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a float array to MXFP4.

    Returns (codes, scales_exp): codes uint8 (0..15) per element, flattened
    row-major; scales_exp int64 block exponents (value = 2**exp).

    Round-to-nearest on the E2M1 grid via midpoint boundaries; exact ties
    resolve to the larger magnitude (deterministic; encode/decode symmetric).
    """
    flat = np.ascontiguousarray(w, dtype=np.float64).ravel()
    n = flat.size
    pad = (-n) % block
    if pad:
        flat = np.concatenate([flat, np.zeros(pad)])
    nblocks = flat.size // block
    blocks = flat.reshape(nblocks, block)
    amax = np.maximum(np.abs(blocks).max(axis=1), 1e-30)
    # scale: power of two with amax/scale <= 6 (E2M1 max magnitude)
    target = amax / 6.0
    exps = np.ceil(np.log2(target)).astype(np.int64)
    exps = np.clip(exps, -127, 127)
    scale_vals = 2.0 ** exps
    scaled = blocks / scale_vals[:, None]
    scaled = np.clip(scaled, -6.0, 6.0)
    # nearest grid point: searchsorted midpoints; ties -> larger point
    a = np.abs(scaled)
    idx = np.searchsorted(_BOUNDS, a, side="left")  # 0..7 grid index
    sign = (scaled < 0) & (a != 0)
    codes = idx + sign.astype(np.int64) * 8
    return codes.ravel().astype(np.uint8), exps


def dequantize_mxfp4(codes: np.ndarray, scales_exp: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Inverse of quantize_mxfp4 for the codes stream (lossless re. codes)."""
    flat_codes = codes.ravel().astype(np.int64)
    nblocks = flat_codes.size // block
    vals = E2M1_VALUES[flat_codes[: nblocks * block]].reshape(nblocks, block)
    out = (vals * (2.0 ** scales_exp.astype(np.float64))[:, None]).ravel()
    return out


# --------------------------------------------------------- varint / bits ----


class BitWriter:
    """MSB-first bit writer for sub-byte codes and packed nibbles."""

    def __init__(self):
        self.buf = bytearray()
        self.cur = 0
        self.nbits = 0

    def write_bits(self, value: int, nbits: int):
        value &= (1 << nbits) - 1
        self.cur = (self.cur << nbits) | value
        self.nbits += nbits
        while self.nbits >= 8:
            self.buf.append((self.cur >> (self.nbits - 8)) & 0xFF)
            self.nbits -= 8

    def write_uvarint(self, v: int):
        if self.nbits:  # byte-align before appending raw bytes
            self.buf.append((self.cur << (8 - self.nbits)) & 0xFF)
            self.cur = 0
            self.nbits = 0
        while True:
            b = v & 0x7F
            v >>= 7
            if v:
                self.buf.append(b | 0x80)
            else:
                self.buf.append(b)
                break

    def finish(self) -> bytes:
        if self.nbits:
            self.buf.append((self.cur << (8 - self.nbits)) & 0xFF)
            self.cur = 0
            self.nbits = 0
        return bytes(self.buf)


class BitReader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0  # byte pos
        self.bitpos = 0

    def read_bits(self, nbits: int) -> int:
        v = 0
        for _ in range(nbits):
            byte = self.data[self.pos] if self.pos < len(self.data) else 0
            bit = (byte >> (7 - self.bitpos)) & 1
            v = (v << 1) | bit
            self.bitpos += 1
            if self.bitpos == 8:
                self.bitpos = 0
                self.pos += 1
        return v

    def read_uvarint(self) -> int:
        if self.bitpos:  # byte-align to mirror the writer
            self.bitpos = 0
            self.pos += 1
        shift = 0
        val = 0
        while True:
            b = self.data[self.pos]
            self.pos += 1
            val |= (b & 0x7F) << shift
            if not (b & 0x80):
                return val
            shift += 7


def uvarint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


_VAR_THRESH = np.array([2**7, 2**14, 2**21, 2**28, 2**35, 2**42], dtype=np.int64)


def varint_encode_array(vals: np.ndarray) -> bytes:
    """Vectorized LEB128 varints for a non-negative int array."""
    v = np.asarray(vals, dtype=np.int64).ravel()
    if v.size == 0:
        return b""
    nb = (np.searchsorted(_VAR_THRESH, v, side="right") + 1).astype(np.int64)
    starts = np.cumsum(nb) - nb
    out = np.zeros(int(nb.sum()), dtype=np.uint8)
    plane = 0
    remaining = v.copy()
    while True:
        cont = remaining >= 0x80
        plane_bytes = ((remaining & 0x7F) | np.where(cont, 0x80, 0)).astype(np.uint8)
        need = nb > plane
        out[starts[need] + plane] = plane_bytes[need]
        if not cont.any():
            break
        remaining = remaining >> 7
        plane += 1
    return out.tobytes()


def varint_decode_array(buf: bytes) -> np.ndarray:
    b = np.frombuffer(buf, dtype=np.uint8)
    if b.size == 0:
        return np.array([], dtype=np.int64)
    ends = np.flatnonzero((b & 0x80) == 0)
    starts = np.concatenate([[0], ends[:-1] + 1])
    nb = (ends - starts + 1).astype(np.int64)
    out = np.zeros(ends.size, dtype=np.int64)
    maxnb = int(nb.max())
    for k in range(maxnb):
        m = nb > k
        out[m] |= (b[starts[m] + k] & 0x7F).astype(np.int64) << (7 * k)
    return out


def zigzag_encode(vals: Iterable[int]) -> list[int]:
    return [(v << 1) - (v >> 63) if v < 0 else v << 1 for v in vals]


def zigzag_decode(z: int) -> int:
    return (z >> 1) ^ -(z & 1)


# ------------------------------------------------- streaming safetensors ----


class TensorStore:
    """Streaming access over one or more safetensors files (torch backend:
    numpy cannot represent bfloat16). Tensors load one at a time."""

    def __init__(self, model_dir: str):
        from safetensors import safe_open

        self.model_dir = model_dir
        files = [f for f in os.listdir(model_dir) if f.endswith(".safetensors")]
        self.handles = {}
        self.shapes = {}
        for fn in sorted(files):
            h = safe_open(os.path.join(model_dir, fn), framework="pt")
            for k in h.keys():
                self.handles[k] = h
                sl = h.get_slice(k)
                self.shapes[k] = tuple(sl.get_shape())
        self.keys = list(self.handles)

    def shape(self, key: str) -> tuple:
        return self.shapes[key]

    def get(self, key: str) -> np.ndarray:
        """Returns float32 numpy (exact for bf16 inputs); large tensors stay lean."""
        import torch

        t = self.handles[key].get_tensor(key)
        return t.to(torch.float32).numpy()

    def get_bf16(self, key: str) -> np.ndarray:
        """Raw bf16 bits as uint16 view (half the memory)."""
        import torch

        t = self.handles[key].get_tensor(key)
        return t.view(torch.uint16).numpy()

    def get_rows(self, key: str, rows: list) -> np.ndarray:
        """Stream specific rows of a [N, H] tensor as float32 without loading all."""
        import torch

        sl = self.handles[key].get_slice(key)
        out = np.empty((len(rows), self.shapes[key][1]), dtype=np.float32)
        for i, r in enumerate(rows):
            out[i] = sl[int(r)].to(torch.float32).numpy()
        return out


def model_facts(store: TensorStore) -> dict:
    """Extract MoE layout facts from tensor names (robust to prefix changes)."""
    import re

    pat = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")
    layers, experts, projs = set(), set(), set()
    prefix = None
    for k in store.keys:
        m = pat.search(k)
        if m:
            layers.add(int(m.group(1)))
            experts.add(int(m.group(2)))
            projs.add(m.group(3))
            if prefix is None:
                prefix = k[: m.start()]  # e.g. model.language_model.
    gate_shape = None
    for k in store.keys:
        if re.search(r"layers\.0\.mlp\.gate\.weight$", k):
            gate_shape = store.shape(k)
    return {
        "num_layers": max(layers) + 1 if layers else 0,
        "num_experts": max(experts) + 1 if experts else 0,
        "projs": sorted(projs),
        "expert_key": lambda L, E, P: f"{prefix}layers.{L}.mlp.experts.{E}.{P}_proj.weight",
        "router_key": lambda L: f"{prefix}layers.{L}.mlp.gate.weight",
        "prefix": prefix,
        "router_shape": gate_shape,
    }


def save_json(path: str, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)


def load_json(path: str):
    with open(path) as fh:
        return json.load(fh)


# ------------------------------------------------------------- MXFP3 tier ----
# 3-bit codes with the same E8M0 per-32 block scales: 8 values, sign + 3
# magnitude points {0, .5, 1, 2}. Finer near zero than {0,1,2,4}; max
# magnitude 2 -> scale target amax/2.
E2M1_SUB3 = np.array([0.0, 0.5, 1.0, 2.0, -0.0, -0.5, -1.0, -2.0], dtype=np.float64)
_BOUNDS3 = np.array([0.25, 0.75, 1.5], dtype=np.float64)


def quantize_mxfp3(w: np.ndarray, block: int = BLOCK) -> tuple[np.ndarray, np.ndarray]:
    """Quantize to 3-bit codes (uint8 0..7) + E8M0 exponents per block."""
    flat = np.ascontiguousarray(w, dtype=np.float64).ravel()
    n = flat.size
    pad = (-n) % block
    if pad:
        flat = np.concatenate([flat, np.zeros(pad)])
    nblocks = flat.size // block
    blocks = flat.reshape(nblocks, block)
    amax = np.maximum(np.abs(blocks).max(axis=1), 1e-30)
    exps = np.ceil(np.log2(amax / 2.0)).astype(np.int64)
    exps = np.clip(exps, -127, 127)
    scaled = blocks / (2.0 ** exps)[:, None]
    scaled = np.clip(scaled, -2.0, 2.0)
    a = np.abs(scaled)
    idx = np.searchsorted(_BOUNDS3, a, side="left")
    sign = (scaled < 0) & (a != 0)
    codes = idx + sign.astype(np.int64) * 4
    return codes.ravel().astype(np.uint8), exps


def dequantize_mxfp3(codes: np.ndarray, scales_exp: np.ndarray, block: int = BLOCK) -> np.ndarray:
    flat_codes = codes.ravel().astype(np.int64)
    nblocks = flat_codes.size // block
    vals = E2M1_SUB3[flat_codes[: nblocks * block]].reshape(nblocks, block)
    out = (vals * (2.0 ** scales_exp.astype(np.float64))[:, None]).ravel()
    return out


# packed3: 8 codes per 3 bytes, vectorized bit-packing (MSB-first per group)
def packed3_encode(codes: np.ndarray) -> bytes:
    flat = codes.ravel().astype(np.uint8)
    n = flat.size
    ngroups = n // 8
    tail = flat[ngroups * 8 :]
    out = np.empty(ngroups * 3, dtype=np.uint8)
    if ngroups:
        g = flat[: ngroups * 8].reshape(ngroups, 8).astype(np.uint32)
        v = (g[:, 0] << 21) | (g[:, 1] << 18) | (g[:, 2] << 15) | (g[:, 3] << 12) | (g[:, 4] << 9) | (g[:, 5] << 6) | (g[:, 6] << 3) | g[:, 7]
        out[0::3] = (v >> 16) & 0xFF
        out[1::3] = (v >> 8) & 0xFF
        out[2::3] = v & 0xFF
    buf = bytearray(out.tobytes())
    if tail.size:
        bw = BitWriter()
        for c in tail.tolist():
            bw.write_bits(int(c), 3)
        buf += bw.finish()
    return bytes(buf)


def packed3_decode(buf: bytes, count: int) -> np.ndarray:
    ngroups = count // 8
    out = np.empty(ngroups * 8, dtype=np.uint8)
    if ngroups:
        arr = np.frombuffer(buf[: ngroups * 3], dtype=np.uint8).astype(np.uint32)
        v = (arr[0::3] << 16) | (arr[1::3] << 8) | arr[2::3]
        g = np.empty((ngroups, 8), dtype=np.uint8)
        for j in range(8):
            g[:, j] = (v >> (21 - 3 * j)) & 0x7
        out = g.ravel()
    tail_n = count - ngroups * 8
    if tail_n:
        br = BitReader(buf[ngroups * 3 :])
        tail = [br.read_bits(3) for _ in range(tail_n)]
        out = np.concatenate([out, np.array(tail, dtype=np.uint8)])
    return out[:count]
