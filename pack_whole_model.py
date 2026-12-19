"""MORPH v2 — whole-model packer: EVERY matrix goes through the code tables.

No raw weight matrices anywhere. Every 2-D tensor (routed experts, GDN
projections, attention, shared expert, router, embedding) is quantized to
MXFP4 (4-bit) or MXFP3 (3-bit) codes with one E8M0 scale per 32-element
block, and stored as packed codes + scales in a single indexed bundle.
Tiny 1-D tensors (norms, biases, A_log, dt_bias — ~0.2 MB total) stay raw
fp32: they are parameters, not matrices, and coding them costs more than
it saves.

Width plan: all-3-bit baseline, then the most sensitivity-ranked tensors
are upgraded to 4-bit while the global byte budget holds (greedy proxy
for the MILP; sensitivity = relative Frobenius error of 4-bit quantized
vs source weights).

Bundle layout: morph_whole.bin (concatenated per-tensor blobs) +
whole_model_manifest.json (per-tensor offset/bytes/bits/n/shape and
scales offset). The embedding is quantized in 8192-row chunks; chunk
element counts are multiples of 32 (and of 8), so packed codes and block
scales concatenate losslessly.

Verification: for every coded tensor, codes decoded from the packed blob
must equal codes computed directly from the source weights (bit-exact).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from morph_common import (  # noqa: E402
    TensorStore,
    dequantize_mxfp3,
    dequantize_mxfp4,
    packed3_encode,
    quantize_mxfp3,
    quantize_mxfp4,
    save_json,
)
from code_tables import packed4_decode, packed4_encode, rle_bytes_decode, rle_bytes_encode  # noqa: E402
from morph_common import packed3_decode  # noqa: E402

OUT = "/home/z/my-project/morph_out"
MDIR = "/home/z/my-project/models/qwen35-2b-moe-abliterated"
EMBED_CHUNK = 8192  # rows per chunk for the [248320, 2048] embedding
BUDGET = int(0.80e9)  # coded-bytes budget for the bundle payload
SCALE_BYTES_PER_BLOCK = 0.7  # measured RLE estimate


def pack_codes(codes: np.ndarray, bits: int) -> bytes:
    return packed4_encode(codes) if bits == 4 else packed3_encode(codes)


def unpack_codes(buf: bytes, n: int, bits: int) -> np.ndarray:
    return packed4_decode(buf, n) if bits == 4 else packed3_decode(buf, n)


def quantize(w: np.ndarray, bits: int):
    return quantize_mxfp4(w) if bits == 4 else quantize_mxfp3(w)


def dequantize(codes: np.ndarray, se: np.ndarray, bits: int) -> np.ndarray:
    return dequantize_mxfp4(codes, se) if bits == 4 else dequantize_mxfp3(codes, se)


def tensor_sensitivity(w: np.ndarray) -> float:
    """Relative Frobenius error of 4-bit quantization (ranking signal)."""
    codes, se = quantize_mxfp4(w)
    wq = dequantize_mxfp4(codes, se).reshape(w.shape)
    den = np.linalg.norm(w.ravel())
    return 0.0 if den < 1e-12 else float(np.linalg.norm((w - wq).ravel()) / den)


def scales_est(n: int) -> int:
    return int((n // 32 + 1) * SCALE_BYTES_PER_BLOCK) + 8


def main():
    t00 = time.time()
    st = TensorStore(MDIR)

    matrix_keys, raw_keys = [], []
    for k in st.keys:
        (matrix_keys if len(st.shape(k)) == 2 else raw_keys).append(k)
    print(f"matrices to code: {len(matrix_keys)}; raw 1-D tensors: {len(raw_keys)}", flush=True)

    # ---- pass 1: sensitivity of every matrix ----
    sens = {}
    t0 = time.time()
    for i, k in enumerate(matrix_keys):
        if "embed_tokens" in k:
            w = st.get_rows(k, list(range(2048)))  # sample for ranking
        else:
            w = st.get(k)
        sens[k] = tensor_sensitivity(w)
        del w
        if (i + 1) % 300 == 0:
            print(f"  sens {i+1}/{len(matrix_keys)} ({time.time()-t0:.0f}s)", flush=True)
    save_json(os.path.join(OUT, "sensitivity_whole.json"), sens)
    print(f"sensitivity done in {time.time()-t0:.0f}s", flush=True)

    # ---- pass 2: width plan (all-3 baseline, greedy 4-bit upgrades) ----
    est = {}
    for k in matrix_keys:
        n = int(np.prod(st.shape(k)))
        est[k] = {"b3": coded_b(n, 3), "b4": coded_b(n, 4)}
    cur = sum(est[k]["b3"] for k in matrix_keys)
    order = sorted(matrix_keys, key=lambda k: sens[k], reverse=True)
    plan, upgraded = {}, 0
    for k in order:
        delta = est[k]["b4"] - est[k]["b3"]
        if cur + delta <= BUDGET:
            plan[k], cur, upgraded = 4, cur + delta, upgraded + 1
    for k in matrix_keys:
        plan.setdefault(k, 3)
    print(f"plan: {upgraded} at 4-bit, {len(matrix_keys)-upgraded} at 3-bit; est {cur/1e9:.3f} GB", flush=True)
    save_json(os.path.join(OUT, "width_plan.json"), plan)

    # ---- pass 3: pack + verify every tensor ----
    manifest = {"tensors": []}
    blob = open(os.path.join(OUT, "morph_whole.bin"), "wb")
    offset = 0
    exact_n = t0 = 0
    for i, k in enumerate(matrix_keys):
        bits = plan[k]
        shape = st.shape(k)
        n = int(np.prod(shape))
        if "embed_tokens" in k:
            nrow, ncols = shape
            code_bufs, scale_all = [], []
            ok_all = True
            for r0 in range(0, nrow, EMBED_CHUNK):
                rows = list(range(r0, min(r0 + EMBED_CHUNK, nrow)))
                w = st.get_rows(k, rows)
                codes, se = quantize(w, bits)
                cb = pack_codes(codes, bits)
                ok_all &= bool(np.array_equal(codes, unpack_codes(cb, codes.size, bits)))
                code_bufs.append(cb)
                scale_all.append(se.astype(np.int8))
                del w, codes
            codes_buf = b"".join(code_bufs)
            se_all = np.concatenate(scale_all)
            ok = ok_all
            del scale_all, code_bufs
        else:
            w = st.get(k)
            codes, se = quantize(w, bits)
            codes_buf = pack_codes(codes, bits)
            ok = bool(np.array_equal(codes, unpack_codes(codes_buf, codes.size, bits)))
            del w, codes
        sraw = se_all.astype(np.int8).tobytes() if "embed_tokens" in k else se.astype(np.int8).tobytes()
        srle = rle_bytes_encode(sraw)
        if len(srle) < len(sraw):
            sbuf, sbytes, smeth = srle, len(srle), 1
        else:
            sbuf, sbytes, smeth = sraw, len(sraw), 0
        blob.write(codes_buf)
        blob.write(sbuf)
        manifest["tensors"].append({
            "key": k, "shape": list(shape), "bits": bits, "n": n,
            "codes_off": offset, "codes_bytes": len(codes_buf),
            "scales_off": offset + len(codes_buf), "scales_bytes": sbytes,
            "scales_meth": smeth, "bf16_bytes": n * 2, "exact": ok,
        })
        offset += len(codes_buf) + sbytes
        exact_n += int(ok)
        if not ok:
            print(f"  MISMATCH {k}", flush=True)
        if (i + 1) % 100 == 0:
            print(f"  pack {i+1}/{len(matrix_keys)} exact={exact_n} ({time.time()-t0:.0f}s)", flush=True)
    t_pack = time.time() - t0

    # ---- raw 1-D tensors ----
    t0 = time.time()
    for k in raw_keys:
        w = st.get(k)
        buf = w.astype(np.float32).tobytes()
        blob.write(buf)
        manifest["tensors"].append({
            "key": k, "shape": list(w.shape), "bits": 0, "n": int(w.size),
            "raw_off": offset, "raw_bytes": len(buf), "bf16_bytes": int(w.size) * 2,
        })
        offset += len(buf)
        del w
    blob.close()

    coded = sum(t["codes_bytes"] + t["scales_bytes"] for t in manifest["tensors"] if t["bits"] > 0)
    rawb = sum(t["raw_bytes"] for t in manifest["tensors"] if t["bits"] == 0)
    meta = {
        "model": "luvette/Qwen3.5-2B-MoE-A1.3B-abliterated",
        "coded_matrices": sum(1 for t in manifest["tensors"] if t["bits"] > 0),
        "raw_1d": sum(1 for t in manifest["tensors"] if t["bits"] == 0),
        "exact": exact_n,
        "coded_bytes": coded,
        "raw_bytes": rawb,
        "total_bytes": coded + rawb,
        "pack_seconds": round(t_pack, 1),
    }
    manifest["meta"] = meta
    save_json(os.path.join(OUT, "whole_model_manifest.json"), manifest)
    print(f"PACK DONE: exact {exact_n}/{len(matrix_keys)}; coded {coded/1e9:.3f} GB + raw {rawb/1e6:.1f} MB = {(coded+rawb)/1e9:.3f} GB", flush=True)
    print(f"elapsed {time.time()-t00:.0f}s", flush=True)


def coded_b(n: int, bits: int) -> int:
    return (n * bits + 7) // 8 + scales_est(n)


if __name__ == "__main__":
    main()
