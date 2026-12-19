"""MORPH v3 — hybrid codec: 4-bit values + 1-bit position tables + equations.

ONE pipeline (no split): every BF16 weight becomes exactly 4 bits (uniform
16-level per-tensor grid) — 8x smaller than the 2-byte source. Each distinct
code gets its own position table; per table the cheapest of:

    equations  stride / grid / row-span / col-span / modulo rules with
               exception lists (basic algebra; MDL-gated: a rule is accepted
               only when it covers more than it costs)
    bitmap     1 bit per cell — the "positions are just 1 bit" representation
    delta      sorted positions as varint gaps — the explicit list
    rle        run-length indicator stream — a compressed sequence

Per tensor the tables compete against the dense fallbacks: packed 4-bit codes
(0.5 B/elem) and zstd bit-planes of the code stream. Everything counts toward
the final size: rule fields, exception residuals, table headers, scales.

Bit-exactness: decode reproduces the 4-bit CODES exactly (verified per
tensor). The codes are a lossy 4-bit representation of the BF16 original by
design — "each weight is now 4 bits". Exact reconstruction is of the coded
form, the convention this repo already uses for MXFP4.

Segments: tensors larger than ~192 MiB are stored as ~96 MiB self-contained
segments so RAM stays bounded for any tensor size (same convention as
codec_lossless).

Records (little-endian):
  strategy 0 TABLES : u8 0 | u8 bits | u8 ncode | u32 n | u32 ncols |
                      per occupied code: (u8 code, u8 method, u32 len, payload)
                      | f32 lo | f32 scale
  strategy 1 RAWX  : u8 1 | u8 bits | u32 n | f32 lo | f32 scale | packed codes
  strategy 2 PLANES : u8 2 | u8 bits | u32 n | f32 lo | f32 scale |
                      bits x (u8 method, u32 len) | payloads (0 raw, 1 zstd)
  strategy 4 RAWZ   : u8 4 | u8 bits | u32 n | f32 lo | f32 scale |
                      u32 clen | zstd(packed codes)
  strategy 3 SEGS  : u8 3 | u32 n_words | u32 n_seg | u32 seg_words | subs
"""
from __future__ import annotations

import json
import mmap
import os
import struct

import numpy as np
import zstandard as zstd

from code_tables import (
    METHOD_DELTA,
    METHOD_RAW4,
    METHOD_RLE,
    METHOD_RULES,
    delta_decode,
    delta_encode,
    mine_candidate_rules,
    packed4_decode,
    packed4_encode,
    rule_positions,
    rules_decode,
    rules_encode,
    rle_decode,
    rle_encode,
)
from codec_lossless import BIG_SEG_MIN, SEG_WORDS, RawSafeStore, family_of
from morph_common import packed3_decode, packed3_encode

METHOD_BITMAP = 5          # new in v3: 1 bit per cell position table
ZSTD_LEVEL = 16            # entropy-coding level for planes and nibble stream
ZCTX = zstd.ZstdCompressor(level=ZSTD_LEVEL)

CHUNK_WORDS = 1 << 22       # 4M-word chunks keep temporaries ~16 MB

DEFAULT_CFG = {
    "max_rules_per_code": 24,
    "mine_min_avg_run": 2.0,   # mine rules only when positions cluster
}

_TABLE_METHOD_NAMES = {
    METHOD_DELTA: "delta",
    METHOD_RLE: "rle",
    METHOD_RULES: "rules",
    METHOD_BITMAP: "bitmap",
}


# --------------------------------------------------------------- quantize ----


def _bf16_chunk_f32(mem, a: int, b: int) -> np.ndarray:
    """Exact BF16 -> float32 widening for words [a, b)."""
    u8 = np.frombuffer(mem[2 * a:2 * b], dtype=np.uint8)
    w32 = (u8[0::2].astype(np.uint32) | (u8[1::2].astype(np.uint32) << 8)) << 16
    return w32.view(np.float32)


def quantize_uniform(raw, bits: int = 4) -> tuple[np.ndarray, float, float]:
    """Chunked uniform quantizer over raw BF16 bytes -> codes + (lo, scale).

    codes[i] = clip(round((x_i - lo) / scale), 0, 2**bits - 1). lo/scale are
    returned in their STORED form (float32) so encode/decode agree bit-for-bit.
    """
    n = len(raw) // 2
    levels = 1 << bits
    lo, hi = float("inf"), float("-inf")
    w = 0
    while w < n:
        b = min(w + CHUNK_WORDS, n)
        f = _bf16_chunk_f32(raw, w, b)
        mn, mx = float(f.min()), float(f.max())
        if mn < lo:
            lo = mn
        if mx > hi:
            hi = mx
        w = b
    scale = (hi - lo) / (levels - 1) if hi > lo else 1.0
    lo32, sc32 = float(np.float32(lo)), float(np.float32(scale))
    codes = np.empty(n, dtype=np.uint8)
    w = 0
    while w < n:
        b = min(w + CHUNK_WORDS, n)
        f = _bf16_chunk_f32(raw, w, b)
        c = np.rint((f.astype(np.float64) - lo32) / sc32)
        np.clip(c, 0, levels - 1, out=c)
        codes[w:b] = c.astype(np.uint8)
        w = b
    return codes, lo32, sc32


def dequant_uniform(codes: np.ndarray, lo: float, scale: float) -> np.ndarray:
    return (lo + scale * codes.astype(np.float64)).astype(np.float32)


# ----------------------------------------------------------------- bitmap ----


def bitmap_encode(T: np.ndarray, n: int) -> bytes:
    """Position table as a bitmap: exactly 1 bit per cell, ceil(n/8) bytes."""
    mask = np.zeros(n, dtype=bool)
    mask[T] = True
    return np.packbits(mask).tobytes()


def bitmap_decode(buf: bytes, n: int) -> np.ndarray:
    return np.flatnonzero(np.unpackbits(np.frombuffer(buf, dtype=np.uint8), count=n))


# ------------------------------------------------------------ table menu ----


def encode_table(T: np.ndarray, n: int, ncols: int, cfg: dict):
    """Cheapest representation of one code's position table T (sorted).

    Returns (method, payload_bytes, byte_len) — the spec's menu: explicit
    list (delta), compressed sequence (RLE), equations + residuals (rules),
    bitmap (1 bit/cell).
    """
    cands = []
    # delta/RLE payloads cost >= ~2 bytes/position; the bitmap is a fixed
    # n/8 bytes. On dominant tables (T.size > n/20) they can never win, and
    # their int64 gap temporaries (11+ B/position) would OOM small hosts —
    # so they are only built where they can pay.
    small_enough = T.size <= max(8_000_000, n // 20)
    db = delta_encode(T) if small_enough else None
    if db is not None:
        cands.append((len(db), METHOD_DELTA, db))
    rb = rle_encode(T, n) if small_enough else None
    if rb is not None:
        cands.append((len(rb), METHOD_RLE, rb))
    bm = bitmap_encode(T, n)
    cands.append((len(bm), METHOD_BITMAP, bm))
    # equations: mine only when positions cluster AND the cheap streams are
    # not already trivially small (mining huge tables costs CPU/RAM — the
    # measured result on real weights is that rules never pay on large
    # tables, so mining is capped at 2M positions)
    if 2 <= T.size <= 2_000_000 and max(len(c[2]) for c in cands) > 512:
        gaps = np.diff(T) if T.size > 1 else np.array([1])
        nruns = 1 + int(np.count_nonzero(gaps != 1))
        avg_run = T.size / nruns
        if avg_run >= cfg.get("mine_min_avg_run", 2.0):
            rules = mine_candidate_rules(T, n, ncols, cap=cfg.get("max_rules_per_code", 24))
            covered = np.zeros(n, dtype=bool)
            for r in rules:
                covered[rule_positions(r, n, ncols)] = True
            Tset = np.zeros(n, dtype=bool)
            Tset[T] = True
            add = np.flatnonzero(Tset & ~covered)
            remove = np.flatnonzero(covered & ~Tset)
            rbuf = rules_encode(rules, add, remove)
            cands.append((len(rbuf), METHOD_RULES, rbuf))
    best = min(cands, key=lambda x: x[0])
    return best[1], best[2], best[0]


def decode_table(payload: bytes, method: int, n: int, ncols: int) -> np.ndarray:
    if method == METHOD_DELTA:
        return delta_decode(payload)
    if method == METHOD_RLE:
        return rle_decode(payload)
    if method == METHOD_BITMAP:
        return bitmap_decode(payload, n)
    if method == METHOD_RULES:
        pos, _, _, _ = rules_decode(payload, n, ncols)
        return pos
    raise ValueError(method)


# --------------------------------------------------------- single record ----


def _code_tables(codes: np.ndarray, levels: int, ncols: int, cfg: dict):
    """All occupied-code tables via one radix argsort (uint8 keys)."""
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes, minlength=levels)
    starts = np.concatenate([[0], np.cumsum(counts)])
    out = []
    for k in range(levels):
        if counts[k] == 0:
            continue
        T = order[starts[k]:starts[k + 1]]
        method, payload, nb = encode_table(T, codes.size, ncols, cfg)
        out.append((k, method, payload, nb))
    return out


def _planes_payloads(codes: np.ndarray, bits: int):
    """zstd bit-planes of the code stream: bits x (method, payload)."""
    planes = []
    for i in range(bits):
        p = np.packbits((codes >> np.uint8(i)) & np.uint8(1)).tobytes()
        z = ZCTX.compress(p)
        if len(z) < len(p):
            planes.append((1, z))
        else:
            planes.append((0, p))
    return planes


def _raw_len(n: int, bits: int) -> int:
    return (n * bits + 7) // 8


def encode_record(raw, shape, bits: int, cfg: dict):
    """Encode one tensor (or segment) of raw BF16 bytes -> (record, stats)."""
    n = len(raw) // 2
    ncols = int(shape[-1]) if len(shape) >= 1 else n
    levels = 1 << bits
    codes, lo, scale = quantize_uniform(raw, bits)
    hist = np.bincount(codes, minlength=levels).tolist()

    # candidate A: per-code position tables (value stored once per table)
    tables = _code_tables(codes, levels, ncols, cfg)
    tables_bytes = 11 + 8 + sum(6 + nb for _, _, _, nb in tables)

    # candidate B: dense packed codes (flat)
    if bits == 4:
        raw_buf = packed4_encode(codes)
    else:
        raw_buf = packed3_encode(codes)
    raw_total = 14 + len(raw_buf)

    # candidate B': zstd entropy-coded packed code stream (the compressed
    # positional sequence; captures adjacent-weight correlation)
    rawz = ZCTX.compress(raw_buf)
    rawz_total = 18 + len(rawz)

    # candidate C: zstd bit-planes of the code stream
    planes = _planes_payloads(codes, bits)
    planes_total = 14 + bits * 5 + sum(len(p) for _, p in planes)

    method_counts = {"delta": 0, "rle": 0, "rules": 0, "bitmap": 0}
    if tables_bytes <= raw_total and tables_bytes <= planes_total:
        rec = bytearray(11)
        rec[0] = 0
        rec[1] = bits
        rec[2] = len(tables)
        rec[3:11] = struct.pack("<II", n, ncols)
        for code, method, payload, _ in tables:
            rec.append(code)
            rec.append(method)
            rec += struct.pack("<I", len(payload))
            rec += payload
        rec += struct.pack("<ff", lo, scale)
        strategy = "tables"
        detail = tables_bytes
        for _, method, _, _ in tables:
            method_counts[_TABLE_METHOD_NAMES[method]] += 1
    elif rawz_total <= raw_total and rawz_total <= planes_total:
        rec = bytearray(6)
        rec[0] = 4
        rec[1] = bits
        rec[2:6] = struct.pack("<I", n)
        rec += struct.pack("<ff", lo, scale)
        rec += struct.pack("<I", len(rawz))
        rec += rawz
        strategy = "raw4z" if bits == 4 else "raw3z"
        detail = rawz_total
        method_counts = None
    elif raw_total <= planes_total:
        rec = bytearray(6)
        rec[0] = 1
        rec[1] = bits
        rec[2:6] = struct.pack("<I", n)
        rec += struct.pack("<ff", lo, scale)
        rec += raw_buf
        strategy = "raw4" if bits == 4 else "raw3"
        detail = raw_total
        method_counts = None
    else:
        rec = bytearray(6)
        rec[0] = 2
        rec[1] = bits
        rec[2:6] = struct.pack("<I", n)
        rec += struct.pack("<ff", lo, scale)
        for meth, p in planes:
            rec += struct.pack("<BI", meth, len(p))
        for _, p in planes:
            rec += p
        strategy = "planes"
        detail = planes_total
        method_counts = None

    stats = {
        "strategy": strategy,
        "bytes": len(rec),
        "detail_bytes": detail,
        "tables": len(tables) if method_counts else 0,
        "method_counts": method_counts,
        "hist": hist,
        "n": n,
    }
    return bytes(rec), stats


def decode_record_codes(buf, off: int = 0):
    """Decode one record -> (exact codes, end_offset). SEGS recurses."""
    strategy = buf[off]
    if strategy == 3:
        n_words, n_seg, seg_words = struct.unpack_from("<III", buf, off + 1)
        out = np.empty(n_words, dtype=np.uint8)
        o = off + 13
        filled = 0
        for _ in range(n_seg):
            codes, o = decode_record_codes(buf, o)
            out[filled:filled + codes.size] = codes
            filled += codes.size
        return out, o
    bits = int(buf[off + 1])
    if strategy == 0:
        ncode = int(buf[off + 2])
        n, ncols = struct.unpack_from("<II", buf, off + 3)
        p = off + 11
        codes = np.zeros(n, dtype=np.uint8)
        for _ in range(ncode):
            code = int(buf[p])
            method = int(buf[p + 1])
            (ln,) = struct.unpack_from("<I", buf, p + 2)
            payload = bytes(buf[p + 6:p + 6 + ln])
            pos = decode_table(payload, method, n, ncols)
            codes[pos.astype(np.int64)] = code
            p += 6 + ln
        p += 8  # lo/scale
        return codes, p
    if strategy == 1:
        (n,) = struct.unpack_from("<I", buf, off + 2)
        p = off + 14
        if bits == 4:
            codes = packed4_decode(bytes(buf[p:p + _raw_len(n, bits)]), n)
        else:
            codes = packed3_decode(bytes(buf[p:p + _raw_len(n, bits)]), n)
        return codes, p + _raw_len(n, bits)
    if strategy == 4:
        (n,) = struct.unpack_from("<I", buf, off + 2)
        (clen,) = struct.unpack_from("<I", buf, off + 14)
        p = off + 18
        packed = zstd.ZstdDecompressor().decompress(bytes(buf[p:p + clen]),
                                                      max_output_size=_raw_len(n, bits) + 64)
        if bits == 4:
            codes = packed4_decode(packed[:_raw_len(n, bits)], n)
        else:
            codes = packed3_decode(packed[:_raw_len(n, bits)], n)
        return codes, p + clen
    if strategy == 2:
        (n,) = struct.unpack_from("<I", buf, off + 2)
        p = off + 14
        metas = []
        for _ in range(bits):
            meth, ln = struct.unpack_from("<BI", buf, p)
            metas.append((meth, ln))
            p += 5
        codes = np.zeros(n, dtype=np.uint8)
        dctx = zstd.ZstdDecompressor()
        for i, (meth, ln) in enumerate(metas):
            chunk = bytes(buf[p:p + ln])
            p += ln
            if meth == 1:
                chunk = dctx.decompress(chunk, max_output_size=(n + 7) // 8 + 16)
            bits_i = np.unpackbits(np.frombuffer(chunk, dtype=np.uint8), count=n)
            codes |= bits_i.astype(np.uint8) << np.uint8(i)
        return codes, p
    raise ValueError(strategy)


def _record_lo_scale(buf, off: int = 0) -> tuple[float, float]:
    """(lo, scale) of a non-SEGS record (for dequantization)."""
    if int(buf[off]) == 0:
        ncode = int(buf[off + 2])
        p = off + 11
        for _ in range(ncode):
            (ln,) = struct.unpack_from("<I", buf, p + 2)
            p += 6 + ln
        return struct.unpack_from("<ff", buf, p)
    return struct.unpack_from("<ff", buf, off + 6)


def iter_subrecords(buf, off: int = 0):
    """Yield (a_words, b_words, sub_record_view) covering a tensor."""
    if int(buf[off]) == 3:
        n_words, n_seg, seg_words = struct.unpack_from("<III", buf, off + 1)
        o = off + 13
        for si in range(n_seg):
            a = si * seg_words
            b = min(a + seg_words, n_words)
            ln = record_len(buf, o)
            yield a, b, buf[o:o + ln]
            o += ln
    else:
        # word count from the record header (strategy 0: off+3, else off+2)
        if int(buf[off]) == 0:
            n = struct.unpack_from("<I", buf, off + 3)[0]
        else:
            n = struct.unpack_from("<I", buf, off + 2)[0]
        ln = record_len(buf, off)
        yield 0, n, buf[off:off + ln]


def record_len(buf, off: int = 0) -> int:
    """Byte length of the record starting at `off` (self-describing)."""
    strategy = buf[off]
    if strategy == 0:
        ncode = int(buf[off + 2])
        p = off + 11
        for _ in range(ncode):
            (ln,) = struct.unpack_from("<I", buf, p + 2)
            p += 6 + ln
        return p + 8 - off
    if strategy == 1:
        bits = int(buf[off + 1])
        (n,) = struct.unpack_from("<I", buf, off + 2)
        return 14 + _raw_len(n, bits)
    if strategy == 4:
        (n,) = struct.unpack_from("<I", buf, off + 2)
        (clen,) = struct.unpack_from("<I", buf, off + 14)
        return 18 + clen
    if strategy == 2:
        bits = int(buf[off + 1])
        p = off + 14
        total = bits * 5
        for _ in range(bits):
            (ln,) = struct.unpack_from("<I", buf, p + 1)
            p += 5
            total += ln
        return 14 + total
    if strategy == 3:
        n_seg = struct.unpack_from("<I", buf, off + 5)[0]
        o = off + 13
        for _ in range(n_seg):
            o += record_len(buf, o)
        return o - off
    raise ValueError(strategy)


def encode_tensor_hybrid(raw, shape, bits: int, cfg: dict):
    """Top-level per-tensor encode (adds SEGS segmentation for huge tensors)."""
    if len(raw) > BIG_SEG_MIN:
        n_words = len(raw) // 2
        n_seg = (n_words + SEG_WORDS - 1) // SEG_WORDS
        rec = bytearray(13)
        rec[0] = 3
        rec[1:13] = struct.pack("<III", n_words, n_seg, SEG_WORDS)
        agg_hist = None
        agg_counts = {"delta": 0, "rle": 0, "rules": 0, "bitmap": 0}
        n_tables = 0
        for si in range(n_seg):
            a = si * SEG_WORDS
            b = min(a + SEG_WORDS, n_words)
            sub, st = encode_record(raw[2 * a:2 * b], shape, bits, cfg)
            rec += sub
            h = st["hist"]
            if agg_hist is None:
                agg_hist = list(h)
            else:
                agg_hist = [x + y for x, y in zip(agg_hist, h)]
            if st["method_counts"]:
                for k, v in st["method_counts"].items():
                    agg_counts[k] += v
                n_tables += st["tables"]
            del sub
        stats = {
            "strategy": "segments",
            "bytes": len(rec),
            "detail_bytes": len(rec),
            "tables": n_tables,
            "method_counts": agg_counts if n_tables else None,
            "hist": agg_hist,
            "n": n_words,
            "n_seg": n_seg,
        }
        return bytes(rec), stats
    return encode_record(raw, shape, bits, cfg)


# ------------------------------------------------------------- pack level ----


class HybridPack:
    """Write/read/verify the whole-checkpoint hybrid pack.

    Cap: `max_pack_mb` (default 600). If the honest pack size exceeds it the
    pack is still written and the verdict is reported — never silently
    truncated.
    """

    def __init__(self, out_dir: str, model_dir: str, bits: int = 4,
                 max_pack_mb: float = 600, cfg: dict | None = None):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self.pack_path = os.path.join(out_dir, "hybrid.pack")
        self.index_path = os.path.join(out_dir, "index.json")
        if str(model_dir).endswith(".gguf"):
            # GGUF checkpoints (e.g. community F16 / Q4_K_M) run through the
            # tool via the dequantizing store adapter (see gguf_store.py)
            from gguf_store import GGUFStore
            self.store = GGUFStore(model_dir)
            self.model_name = f"gguf:{os.path.basename(str(model_dir))}"
        else:
            self.store = RawSafeStore(model_dir)
            self.model_name = "luvette/Qwen3.5-2B-MoE-A1.3B-abliterated"
        self.bits = bits
        self.max_pack_bytes = int(max_pack_mb * 1024 * 1024)
        self.cfg = {**DEFAULT_CFG, **(cfg or {})}
        self._family_fn = getattr(self.store, "family", None) or family_of

    def write(self, log_every: int = 250) -> dict:
        idx, fam = {}, {}
        with open(self.pack_path, "wb") as pk:
            off = 0
            for ti, key in enumerate(self.store.keys):
                raw = self.store.raw_view(key)
                shape = self.store.shape(key)
                rec, stats = encode_tensor_hybrid(raw, shape, self.bits, self.cfg)
                pk.write(rec)
                fam_ = self._family_fn(key)
                idx[key] = {"family": fam_, "shape": list(shape),
                            "bf16_bytes": len(raw), "offset": off, **stats}
                e = fam.setdefault(fam_, [0, 0])
                e[0] += len(raw)
                e[1] += len(rec)
                off += len(rec)
                if ti % log_every == 0:
                    print(f"  [{ti+1}/{len(self.store.keys)}] {key[:58]:<58} "
                          f"{stats['strategy']:<9} {stats['bytes']:>10,} / {len(raw):>10,}",
                          flush=True)
                del raw, rec
        tot_bf16 = sum(v[0] for v in fam.values())
        tot_packed = sum(v[1] for v in fam.values())
        n_weights = tot_bf16 // 2
        under_cap = tot_packed <= self.max_pack_bytes
        summary = {
            "model": self.model_name,
            "codec": f"hybrid: {self.bits}-bit values + 1-bit position tables + equations",
            "bits": self.bits,
            "n_tensors": len(idx),
            "n_weights": n_weights,
            "total_bf16_bytes": tot_bf16,
            "total_packed_bytes": tot_packed,
            "ratio": tot_packed / tot_bf16,
            "bits_per_weight": tot_packed * 8 / n_weights,
            "cap_bytes": self.max_pack_bytes,
            "under_cap": under_cap,
            "cap_headroom_bytes": self.max_pack_bytes - tot_packed,
            "families": {k: {"bf16_bytes": v[0], "packed_bytes": v[1],
                             "ratio": v[1] / v[0]} for k, v in fam.items()},
        }
        json.dump(summary, open(os.path.join(self.out_dir, "summary.json"), "w"), indent=1)
        json.dump(idx, open(self.index_path, "w"))
        verdict = "UNDER" if under_cap else "OVER"
        print(f"HYBRID PACK ({self.bits}-bit): {tot_packed:,} B of {tot_bf16:,} B "
              f"({tot_packed / tot_bf16:.4f}, {tot_packed * 8 / n_weights:.3f} bits/weight)")
        print(f"600MB CAP VERDICT: {verdict} "
              f"(headroom {self.max_pack_bytes - tot_packed:+,} B)")
        return summary

    def load_index(self):
        self.index = json.load(open(self.index_path))
        self._pk = open(self.pack_path, "rb")
        self._map = mmap.mmap(self._pk.fileno(), 0, access=mmap.ACCESS_READ)

    def record(self, key) -> memoryview:
        e = self.index[key]
        return memoryview(self._map)[e["offset"]:e["offset"] + e["bytes"]]

    def verify(self, log_every: int = 400) -> dict:
        """Codes-exact sweep + per-family relative error (vs the BF16 original).

        For every tensor: decode the record, re-quantize the original bytes,
        and require the codes to match bit-exactly. Relative L2 error of the
        dequantized weights is accumulated per family (full coverage,
        chunked).
        """
        ok, bad = 0, []
        fam_err = {}
        for ti, key in enumerate(self.store.keys):
            raw = self.store.raw_view(key)
            e = self.index[key]
            rec = memoryview(self._map)[e["offset"]:e["offset"] + e["bytes"]]
            exact = True
            fam_ = e["family"]
            d = fam_err.setdefault(fam_, [0.0, 0.0, 0])
            # per-segment verification: big tensors are quantized per segment
            for a, b, sub in iter_subrecords(rec):
                codes_dec, _ = decode_record_codes(sub)
                codes_ref, lo, sc = quantize_uniform(raw[2 * a:2 * b], self.bits)
                if not np.array_equal(codes_dec, codes_ref):
                    exact = False
                n = codes_dec.size
                w = 0
                while w < n:
                    cw = min(w + CHUNK_WORDS, n)
                    f = _bf16_chunk_f32(raw, a + w, a + cw)
                    xq = dequant_uniform(codes_dec[w:cw], lo, sc)
                    diff = (xq - f).astype(np.float64)
                    d[0] += float(np.dot(diff, diff))
                    d[1] += float(np.dot(f.astype(np.float64), f.astype(np.float64)))
                    d[2] += cw - w
                    w = cw
            if exact:
                ok += 1
            else:
                bad.append(key)
            if ti % log_every == 0:
                print(f"  verify [{ti+1}/{len(self.store.keys)}] ok={ok}", flush=True)
        rel = {k: (v[0] / v[1]) ** 0.5 if v[1] else 0.0 for k, v in fam_err.items()}
        res = {"ok": ok, "bad": bad, "n": len(self.store.keys),
               "rel_l2_per_family": rel}
        json.dump(res, open(os.path.join(self.out_dir, "verify.json"), "w"), indent=1)
        print(f"VERIFY: {ok}/{len(self.store.keys)} codes-exact"
              + (f"  FAILED: {bad[:5]}" if bad else "  [ALL EXACT]"))
        for k, v in rel.items():
            print(f"  rel-L2 {k:<24} {v:.5f}")
        return res


if __name__ == "__main__":
    import sys

    model_dir = sys.argv[1] if len(sys.argv) > 1 else \
        "/home/z/my-project/models/qwen35-2b-moe-abliterated"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else \
        "/home/z/my-project/morph_out/hybrid"
    mode = sys.argv[3] if len(sys.argv) > 3 else "all"
    bits = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    p = HybridPack(out_dir, model_dir, bits=bits)
    if mode in ("all", "write"):
        p.write()
    if mode in ("all", "verify"):
        p.load_index()
        p.verify()
