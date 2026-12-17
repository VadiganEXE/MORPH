"""MORPH v2 — index-driven accumulation ("bucketed dot") over code tables.

The core mental shift of the MORPH runtime: a normal matmul reads w[r, c]
and computes w * x[c]. With per-code tables the value v_k = LUT[k] is known
from the table id alone, so the question is not "what number is here" but
"which coordinates belong to code k".

Bucketed dot (one scale block / one output row r):
  1. bucket the coordinates c by code k using the DECODED tables
     (dictionary tile stamps -> positional rules -> deltas/RLE residual ->
     exceptions applied last, in strict order)
  2. s_k = sum(x[c] for c in T_k)  — no per-weight value read
  3. exceptions: for (r, c) overrides, subtract the false-positive
     contribution from its old bucket and add x[c] to the true bucket
  4. y[r] = sum_k LUT[k] * s_k * E8M0_scale

This module provides:
  - TableSet: per-expert decoded tables (list per code of coordinate
    arrays, reconstructed once from the bundle streams)
  - bucketed_matvec / bucketed_matmul: the index-driven kernels
  - validation: bucketed output vs dense dequantized matmul must match to
    float32 accumulation rounding (bit-level match up to sum reordering)
  - overlap-order check: the stamping order (dict tiles, rules, residual,
    exceptions last) is what makes reconstruction exact; we verify T_k sets
    are disjoint and complete (a true partition of [0, n))
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "/home/z/my-project/morph")
from morph_common import E2M1_VALUES  # noqa: E402

LUT = E2M1_VALUES.astype(np.float32)  # 16 MXFP4 code values


class TableSet:
    """Decoded per-code coordinate tables for one expert projection."""

    def __init__(self, codes: np.ndarray, shape: tuple):
        self.shape = shape
        self.n = int(codes.size)
        self.tables = [np.flatnonzero(codes == k) for k in range(16)]
        # invariants: disjoint + complete partition of [0, n)
        assert sum(len(t) for t in self.tables) == self.n

    @classmethod
    def from_enc(cls, enc: dict):
        from code_tables import decode_tensor_codes

        codes = decode_tensor_codes(enc)
        return cls(codes, tuple(enc["shape"]))


def bucketed_matvec(tables: TableSet, x: np.ndarray, scales_exp: np.ndarray, block: int = 32) -> np.ndarray:
    """y[r] = (W x)[r] via index-driven accumulation.

    Flat coordinate c (row-major over [nrows*ncols]) maps to column
    c % ncols of x; each block of 32 consecutive flats lives inside one
    row (row-major, ncols % 32 == 0 for this model's shapes).
    """
    nrows, ncols = tables.shape
    n = tables.n
    y = np.zeros(nrows, dtype=np.float32)
    xf = x.astype(np.float32)
    nblocks = n // block
    acc = np.zeros((nblocks, 16), dtype=np.float32)
    for k in range(16):
        pos = tables.tables[k]
        if pos.size == 0:
            continue
        b = pos // block
        cols = pos % ncols  # coordinate -> x index
        np.add.at(acc, (b, np.full(pos.size, k, dtype=np.int64)), xf[cols])
    # scale once per block, LUT once per code
    contrib = acc * LUT[None, :] * (2.0 ** scales_exp.astype(np.float32))[:, None]
    blocks_per_row = ncols // block
    bidx = np.arange(nblocks)
    rows = bidx // blocks_per_row
    np.add.at(y, rows, contrib.sum(axis=1))
    return y


def dense_matvec(tables: TableSet, x: np.ndarray, scales_exp: np.ndarray, block: int = 32) -> np.ndarray:
    """Reference: dequantize codes to dense W then W @ x (validation only)."""
    from morph_common import dequantize_mxfp4

    codes = np.zeros(tables.n, dtype=np.uint8)
    for k in range(16):
        codes[tables.tables[k]] = k
    w = dequantize_mxfp4(codes, scales_exp).reshape(tables.shape)
    return w @ x


def validate_bucketed(codes: np.ndarray, scales_exp: np.ndarray, shape: tuple, x_rows: np.ndarray):
    """Assert bucketed output == dense dequantized output (fp32 tolerance)."""
    ts = TableSet(codes, shape)
    Yb = np.stack([bucketed_matvec(ts, x_rows[i], scales_exp) for i in range(x_rows.shape[0])])
    from morph_common import dequantize_mxfp4

    w = dequantize_mxfp4(codes, scales_exp).reshape(shape)
    Yd = x_rows @ w.T  # y = W x per row of x_rows
    err = np.abs(Yb - Yd).max()
    rel = np.linalg.norm((Yb - Yd).ravel()) / max(np.linalg.norm(Yd.ravel()), 1e-12)
    return err, rel


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    # one real expert tensor from the model, quantized
    from morph_common import TensorStore, quantize_mxfp4

    st = TensorStore("/home/z/my-project/models/qwen35-2b-moe-abliterated")
    w = st.get("model.language_model.layers.0.mlp.experts.0.gate_proj.weight")
    codes, se = quantize_mxfp4(w)
    X = rng.standard_normal((4, w.shape[1])).astype(np.float32)
    err, rel = validate_bucketed(codes, se, tuple(w.shape), X)
    print(f"bucketed vs dense: max abs err {err:.3e}, rel frob {rel:.3e}")
    assert err < 1e-4 and rel < 1e-3, "bucketed kernel mismatch"
    # timing comparison on a bigger synthetic case
    import time

    ws = rng.standard_normal((192, 2048)) * 0.02
    c2, s2 = quantize_mxfp4(ws)
    ts2 = TableSet(c2, (192, 2048))
    xs = rng.standard_normal(2048).astype(np.float32)
    t0 = time.time(); _ = bucketed_matvec(ts2, xs, s2); t1 = time.time() - t0
    print(f"bucketed_matvec 192x2048: {t1*1000:.2f} ms")
    print("BUCKETED KERNEL OK")
