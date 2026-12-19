"""MORPH native codec — representation-lossless GGUF weight packing.

Operates on the ORIGINAL encoded bytes of every tensor. Never dequantizes,
never re-quantizes, never converts formats:
  - F16/BF16/F32 tensors: the exact bit patterns of every value are packed.
  - Q4_K / Q5_0 / Q6_K / Q8_0 tensors: the exact native block bytes are
    packed — packed values, scales, minimums, and every format-specific
    field. Decode reproduces the input bytes byte-for-byte (verified per
    tensor against the live original; sha256 in the index).

The compression menu is format-aware but format-PRESERVING — splitting a
byte stream into the GGML block fields (scales stream, quants stream, ...)
is a partition of the original bytes, so reassembly is exact by
construction. Each stream competes on measured bytes:

  0 RAW      u32 n | payload
  1 ZSTD     u32 n | u32 clen | zstd(payload)
  2 PLANES8  u32 n | 8 x (u8 method u32 len) | payloads     (bit-planes of bytes)
  3 PLANES16 u32 n | 16 x (u8 method u32 len) | payloads    (bit-planes of LE words)
  4 NTABLES  u32 n | u32 ncols | u8 ncode | per occupied byte value:
              (u8 code, u8 method, u32 len, payload) — the positional-table
              representation (equations / bitmap / delta / RLE, MDL-gated)
              applied to native bytes
  5 CHANNELS u32 n | u8 nchan | sub-records — GGML block-field split
              (split is a pure function of the tensor's GGML type)
  6 SEGS     u32 n | u32 nseg | u32 seg_bytes | sub-records (block-aligned)

Two guarantees, per spec:
  - Representation losslessness: decode(pack[i]) == original_bytes[i], exact.
  - Model fidelity: the rebuilt GGUF keeps every tensor's GGML type, ne
    dims, name, and all KV metadata (arch, hyperparams, tokenizer, chat
    template, file_type) — the rebuilt file is structurally identical and
    inference-equivalent to the original.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import time

import numpy as np
import zstandard as zstd

import gguf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codec_hybrid import decode_table, encode_table  # guarded table menu

ZSTD_LEVEL = 16
ZCTX = zstd.ZstdCompressor(level=ZSTD_LEVEL)
DCTX = zstd.ZstdDecompressor()

CHUNK = 1 << 22                    # 4M elements per chunk
SEG_TARGET = 96 << 20              # segment streams above BIG_SEG_MIN
BIG_SEG_MIN = 192 << 20

GGML_QUANT_SIZES = gguf.GGML_QUANT_SIZES
Q = gguf.GGMLQuantizationType

# GGML block field layouts verified against ggml/src/ggml-common.h:
#   block_q8_0 { half d; int8 qs[32]; }                              34 B / 256? -> (32, 34)
#   block_q5_0 { half d; u8 qh[4]; u8 qs[16]; }                      (32, 22)
#   block_q4_K { half d; half dmin; u8 scales[12]; u8 qs[128]; }     (256, 144)
#   block_q6_K { u8 ql[128]; u8 qh[64]; i8 scales[16]; half d; }     (256, 210)
CHANNEL_LAYOUTS = {
    Q.Q8_0: (32, 34, [(0, 2), (2, 34)], [2, 32]),
    Q.Q5_0: (32, 22, [(0, 2), (2, 6), (6, 22)], [2, 4, 16]),
    Q.Q4_K: (256, 144, [(0, 2), (2, 4), (4, 16), (16, 144)], [2, 2, 12, 128]),
    Q.Q6_K: (256, 210, [(0, 128), (128, 192), (192, 208), (208, 210)],
             [128, 64, 16, 2]),
}

DEFAULT_CFG = {
    "zstd_level": ZSTD_LEVEL,
    "ntables_max_n": 8 << 20,       # never build value tables on big streams
    "ntables_max_codes": 64,        # ... and only for low-cardinality bytes
    "table_cfg": {"max_rules_per_code": 24, "mine_min_avg_run": 2.0},
}

_S = {0: "raw", 1: "zstd", 2: "planes8", 3: "planes16", 4: "ntables",
      5: "channels", 6: "segs"}


# ------------------------------------------------------------- byte planes --

def planes8_encode(data) -> list:
    """Bit-plane i of every byte -> packed bits (MSB-first), chunked."""
    n = len(data)
    out = [bytearray() for _ in range(8)]
    arr = np.frombuffer(data, dtype=np.uint8)
    w = 0
    while w < n:
        b = min(w + CHUNK, n)
        bits = np.unpackbits(arr[w:b]).reshape(-1, 8)   # (m, 8)
        for i in range(8):
            out[i] += np.packbits(bits[:, i]).tobytes()
        w = b
    return out


def planes8_decode(payloads, n: int) -> bytes:
    buf = np.empty(n, dtype=np.uint8)
    w = 0
    while w < n:
        b = min(w + CHUNK, n)
        m = b - w
        cols = np.empty((m, 8), dtype=np.uint8)
        for i in range(8):
            bits = np.unpackbits(np.frombuffer(
                payloads[i], dtype=np.uint8, offset=(w + 7) // 8,
                count=(m + 7) // 8))[:m]
            cols[:, i] = bits
        buf[w:b] = np.packbits(cols, axis=1).reshape(-1)
        w = b
    return buf.tobytes()


def planes16_encode(data) -> list:
    """Bit-plane i of every LE uint16 word -> packed bits, chunked."""
    n = len(data)
    assert n % 2 == 0, "odd stream: pad before PLANES16"
    nw = n // 2
    out = [bytearray() for _ in range(16)]
    w = 0
    while w < nw:
        b = min(w + CHUNK, nw)
        words = np.frombuffer(data, dtype=np.uint16, count=b - w, offset=2 * w)
        for i in range(16):
            bits = ((words >> np.uint16(i)) & np.uint16(1)).astype(np.uint8)
            out[i] += np.packbits(bits).tobytes()
        w = b
    return out


def planes16_decode(payloads, n_words: int) -> bytes:
    words = np.empty(n_words, dtype=np.uint16)
    w = 0
    while w < n_words:
        b = min(w + CHUNK, n_words)
        m = b - w
        acc = np.zeros(m, dtype=np.uint16)
        for i in range(16):
            bits = np.unpackbits(np.frombuffer(
                payloads[i], dtype=np.uint8, offset=(w + 7) // 8,
                count=(m + 7) // 8))[:m]
            acc |= bits.astype(np.uint16) << np.uint16(i)
        words[w:b] = acc
        w = b
    return words.tobytes()


def _pack_planes(planes: list, strat_id: int, n_words: int, hdr) -> bytes:
    rec = bytearray(hdr)
    for i, raw in enumerate(planes):
        cz = ZCTX.compress(raw)
        if len(cz) < len(raw):
            rec += struct.pack("<BI", 1, len(cz)) + cz
        else:
            rec += struct.pack("<BI", 0, len(raw)) + raw
        planes[i] = None                      # free early
    return bytes(rec)


def _unpack_planes(buf, off: int, k: int, nbits: int):
    # meta and payload are INTERLEAVED: (meth,len,payload) x k
    want = (nbits + 7) // 8                      # decompressed plane size
    payloads = []
    for _ in range(k):
        meth, ln = struct.unpack_from("<BI", buf, off)
        off += 5
        chunk = bytes(buf[off:off + ln])
        off += ln
        if meth == 1:
            chunk = DCTX.decompress(chunk, max_output_size=want)
        payloads.append(chunk)
    return payloads, off


# ----------------------------------------------------------- value tables --

def _enc_ntables(data, ncols: int, cfg: dict):
    arr = np.frombuffer(data, dtype=np.uint8)
    n = arr.size
    cnt = np.bincount(arr, minlength=256)
    ncode = int(np.count_nonzero(cnt))
    order = np.argsort(arr, kind="stable")
    del arr
    rec = bytearray(struct.pack("<BIII", 4, n, ncols, ncode))
    start = 0
    for code in range(256):
        c = int(cnt[code])
        if not c:
            continue
        T = order[start:start + c]
        method, payload, _ = encode_table(T, n, ncols, cfg["table_cfg"])
        rec += struct.pack("<BBI", code, method, len(payload)) + payload
        start += c
    return bytes(rec), {"method": "ntables", "codes": ncode}


def _dec_ntables(buf, off: int):
    n, ncols, ncode = struct.unpack_from("<III", buf, off + 1)
    off += 13
    codes = np.zeros(n, dtype=np.uint8)
    for _ in range(ncode):
        code, method, ln = struct.unpack_from("<BBI", buf, off)
        off += 6
        payload = bytes(buf[off:off + ln])
        off += ln
        pos = decode_table(payload, method, n, ncols)
        codes[pos.astype(np.int64)] = code
    return codes.tobytes(), off


# ------------------------------------------------------------- channels ----

def split_channels(data, qtype):
    _, ts, layout, _ = CHANNEL_LAYOUTS[qtype]
    n = len(data)
    assert n % ts == 0, f"stream not {qtype}-aligned"
    nb = n // ts
    arr = np.frombuffer(data, dtype=np.uint8).reshape(nb, ts)
    return [np.ascontiguousarray(arr[:, a:b]).tobytes()
            for a, b in layout]


def join_channels(parts, qtype, n: int) -> bytes:
    _, ts, layout, _ = CHANNEL_LAYOUTS[qtype]
    nb = n // ts
    arr = np.empty((nb, ts), dtype=np.uint8)
    for (a, b), part in zip(layout, parts):
        w = b - a
        ch = np.frombuffer(part, dtype=np.uint8)
        assert ch.size == nb * w, (ch.size, nb * w)
        arr[:, a:b] = ch.reshape(nb, w)
    return arr.tobytes()


# --------------------------------------------------------- stream records --

def enc_stream(data, cfg: dict, ncols_hint: int):
    """Best byte-exact record for one byte stream."""
    n = len(data)
    best_rec, best_detail = None, None

    def consider(rec, detail):
        nonlocal best_rec, best_detail
        if best_rec is None or len(rec) < len(best_rec):
            best_rec, best_detail = rec, detail

    consider(struct.pack("<BI", 0, n) + bytes(data), {"method": "raw"})

    c = ZCTX.compress(data)
    consider(struct.pack("<BII", 1, n, len(c)) + c, {"method": "zstd"})
    del c

    planes = planes8_encode(data)
    rec = _pack_planes(planes, 2, n, struct.pack("<BI", 2, n))
    consider(rec, {"method": "planes8"})
    del planes, rec

    if n % 2 == 0:
        planes = planes16_encode(data)
        rec = _pack_planes(planes, 3, n, struct.pack("<BI", 3, n))
        consider(rec, {"method": "planes16"})
        del planes, rec

    if n <= cfg["ntables_max_n"]:
        cnt = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
        if int(np.count_nonzero(cnt)) <= cfg["ntables_max_codes"]:
            ncols = min(ncols_hint or n or 1, n or 1) or 1
            rec, detail = _enc_ntables(data, ncols, cfg)
            consider(rec, detail)
    return best_rec, best_detail


def dec_stream(buf, off: int, qtype):
    """Decode one stream record -> (bytes, new_off). EXACT."""
    s = int(buf[off])
    if s == 0:
        (n,) = struct.unpack_from("<I", buf, off + 1)
        return bytes(buf[off + 5:off + 5 + n]), off + 5 + n
    if s == 1:
        n, clen = struct.unpack_from("<II", buf, off + 1)
        return (DCTX.decompress(bytes(buf[off + 9:off + 9 + clen]),
                                max_output_size=n), off + 9 + clen)
    if s == 2:
        (n,) = struct.unpack_from("<I", buf, off + 1)
        payloads, off2 = _unpack_planes(buf, off + 5, 8, n)
        return planes8_decode(payloads, n), off2
    if s == 3:
        (n,) = struct.unpack_from("<I", buf, off + 1)
        payloads, off2 = _unpack_planes(buf, off + 5, 16, n // 2)
        return planes16_decode(payloads, n // 2), off2
    if s == 4:
        return _dec_ntables(buf, off)
    if s == 5:
        n, nchan = struct.unpack_from("<IB", buf, off + 1)
        o = off + 6
        parts = []
        for _ in range(nchan):
            part, o = dec_stream(buf, o, qtype)
            parts.append(part)
        return join_channels(parts, qtype, n), o
    if s == 6:
        n, nseg, seg = struct.unpack_from("<III", buf, off + 1)
        o = off + 13
        out = bytearray()
        for _ in range(nseg):
            part, o = dec_stream(buf, o, qtype)
            out += part
        return bytes(out), o
    raise ValueError(f"bad strategy {s}")


def _stream_len(buf, off: int) -> int:
    s = int(buf[off])
    if s == 0:
        return 5 + struct.unpack_from("<I", buf, off + 1)[0]
    if s == 1:
        return 9 + struct.unpack_from("<II", buf, off + 1)[1]
    if s in (2, 3):
        k = 8 if s == 2 else 16
        (n,) = struct.unpack_from("<I", buf, off + 1)
        o = off + 5
        tot = 5
        for _ in range(k):
            (_, ln) = struct.unpack_from("<BI", buf, o)
            o += 5 + ln
            tot += 5 + ln
        return tot
    if s == 4:
        _, n, _, ncode = struct.unpack_from("<BIII", buf, off)
        o = off + 13
        tot = 13
        for _ in range(ncode):
            (_, ln) = struct.unpack_from("<I", buf, o + 2)
            o += 6 + ln
            tot += 6 + ln
        return tot
    if s == 5:
        n, nchan = struct.unpack_from("<IB", buf, off + 1)
        o = off + 6
        tot = 6
        for _ in range(nchan):
            ln = _stream_len(buf, o)
            o += ln
            tot += ln
        return tot
    if s == 6:
        n, nseg, seg = struct.unpack_from("<III", buf, off + 1)
        o = off + 13
        tot = 13
        for _ in range(nseg):
            ln = _stream_len(buf, o)
            o += ln
            tot += ln
        return tot
    raise ValueError(s)


# -------------------------------------------------------- tensor records --

def encode_tensor_native(mv, qtype, cfg: dict):
    """Whole-tensor record for the native bytes of one GGUF tensor."""
    n = len(mv)
    if n > BIG_SEG_MIN:
        tsize = GGML_QUANT_SIZES[qtype][1]
        seg = (SEG_TARGET // tsize) * tsize
        if seg == 0:
            seg = SEG_TARGET
        nseg = (n + seg - 1) // seg
        rec = bytearray(struct.pack("<BIII", 6, n, nseg, seg))
        details = []
        for i in range(nseg):
            a = i * seg
            b = min(a + seg, n)
            sub, d = enc_stream(bytes(mv[a:b]), cfg, _ncols_for(qtype))
            rec += sub
            details.append(d)
            if (i + 1) % 4 == 0:
                print(f"    seg {i+1}/{nseg} rec={len(rec):,}", flush=True)
        return bytes(rec), {"method": "segs", "n": n, "nseg": nseg}

    cands = []
    rec, d = enc_stream(bytes(mv), cfg, _ncols_for(qtype))
    cands.append((len(rec), rec, d))
    if qtype in CHANNEL_LAYOUTS and n % GGML_QUANT_SIZES[qtype][1] == 0:
        parts = split_channels(bytes(mv), qtype)
        layout = CHANNEL_LAYOUTS[qtype][3]
        crec = bytearray(struct.pack("<BIB", 5, n, len(parts)))
        ok = True
        for part, ncols in zip(parts, layout):
            sub, _ = enc_stream(part, cfg, ncols)
            crec += sub
            if len(crec) >= cands[0][0]:
                ok = False
                break                      # cannot beat direct; stop early
        if ok:
            cands.append((len(crec), bytes(crec), {"method": "channels"}))
        del parts, crec
    ln, rec, d = min(cands, key=lambda x: x[0])
    return rec, d


def decode_tensor_native(buf, off: int, qtype):
    return dec_stream(buf, off, qtype)


def _ncols_for(qtype) -> int:
    return CHANNEL_LAYOUTS[qtype][3][0] if qtype in CHANNEL_LAYOUTS else 4096


# --------------------------------------------------------------- family --

def family_of_gguf(name: str) -> str:
    n = name.lower()
    if n.startswith("token_embd") or n.startswith("output"):
        return "embeddings(tied lm_head)"
    if "ffn_" in n and n.endswith("_exps.weight"):
        return "routed_experts"
    if "shexp" in n:
        return "shared_expert"
    if "ffn_gate_inp" in n:
        return "router_gate"
    if "attn_qkv" in n or "attn_gate" in n or "ssm_" in n:
        return "gdn_linear_attn"
    if "norm" in n:
        return "norms"
    if n.startswith("blk.") and ".attn_" in n:
        return "softmax_attention"
    return "other"


# ------------------------------------------------------------------ pack --

class NativePack:
    """Write/verify a representation-lossless pack of a whole GGUF file."""

    def __init__(self, out_dir: str, gguf_path: str, cfg: dict | None = None):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self.gguf_path = str(gguf_path)
        self.pack_path = os.path.join(out_dir, "native.pack")
        self.index_path = os.path.join(out_dir, "index.json")
        self.cfg = {**DEFAULT_CFG, **(cfg or {})}
        self.reader = gguf.GGUFReader(self.gguf_path, "r")
        self.n_total = sum(int(t.n_bytes) for t in self.reader.tensors)

    def _raw(self, t):
        return memoryview(self.reader.data)[t.data_offset:
                                            t.data_offset + t.n_bytes]

    def write(self, log_every: int = 80) -> dict:
        idx, by_type = {}, {}
        off = 0
        with open(self.pack_path, "wb") as pk:
            for ti, t in enumerate(self.reader.tensors):
                raw = self._raw(t)
                sha = hashlib.sha256()
                for w in range(0, len(raw), 1 << 22):
                    sha.update(raw[w:w + (1 << 22)])
                rec, detail = encode_tensor_native(raw, t.tensor_type, self.cfg)
                pk.write(rec)
                e = by_type.setdefault(t.tensor_type.name, [0, 0, 0])
                e[0] += t.n_bytes
                e[1] += len(rec)
                e[2] += 1
                idx[t.name] = {
                    "ggml_type": int(t.tensor_type),
                    "type_name": t.tensor_type.name,
                    "ne": [int(x) for x in t.shape],
                    "n_bytes": int(t.n_bytes),
                    "sha256": sha.hexdigest(),
                    "offset": off,
                    "bytes": len(rec),
                    "strategy": detail["method"],
                    "family": family_of_gguf(t.name),
                }
                off += len(rec)
                if ti % log_every == 0 or ti == len(self.reader.tensors) - 1:
                    print(f"  [{ti+1}/{len(self.reader.tensors)}] "
                          f"{t.name[:48]:<48} {t.tensor_type.name:<6} "
                          f"{detail['method']:<9} {len(rec):>11,} / "
                          f"{t.n_bytes:>11,}", flush=True)
                del rec
        tot = self.n_total
        packed = off
        summary = {
            "model": os.path.basename(self.gguf_path),
            "codec": "native: representation-lossless (exact bytes in/out)",
            "n_tensors": len(idx),
            "total_native_bytes": tot,
            "total_packed_bytes": packed,
            "ratio": packed / tot,
            "by_type": {k: {"native": v[0], "packed": v[1],
                            "tensors": v[2],
                            "ratio": v[1] / v[0]} for k, v in by_type.items()},
        }
        json.dump(summary, open(os.path.join(self.out_dir, "summary.json"), "w"),
                  indent=1)
        json.dump(idx, open(self.index_path, "w"))
        print(f"NATIVE PACK: {packed:,} B of {tot:,} B ({packed/tot:.4f})")
        return summary

    def load_index(self):
        self.index = json.load(open(self.index_path))
        self._pk = open(self.pack_path, "rb")
        import mmap
        self._map = mmap.mmap(self._pk.fileno(), 0, access=mmap.ACCESS_READ)

    def record(self, name) -> memoryview:
        e = self.index[name]
        return memoryview(self._map)[e["offset"]:e["offset"] + e["bytes"]]

    def verify(self, log_every: int = 80) -> dict:
        """BYTE-FOR-BYTE sweep: decoded record vs the live original bytes."""
        ok, bad = 0, []
        for ti, t in enumerate(self.reader.tensors):
            raw = self._raw(t)
            e = self.index[t.name]
            rec = self.record(t.name)
            dec, _ = decode_tensor_native(rec, 0, gguf.GGMLQuantizationType(
                e["ggml_type"]))
            exact = len(dec) == len(raw)
            if exact:
                for w in range(0, len(raw), 1 << 22):
                    if bytes(raw[w:w + (1 << 22)]) != dec[w:w + (1 << 22)]:
                        exact = False
                        break
            if exact:
                ok += 1
            else:
                bad.append(t.name)
            del dec
            if ti % log_every == 0:
                print(f"  verify [{ti+1}/{len(self.reader.tensors)}] "
                      f"exact={ok}", flush=True)
        res = {"byte_exact": ok, "failed": bad,
               "n": len(self.reader.tensors)}
        json.dump(res, open(os.path.join(self.out_dir, "verify.json"), "w"),
                  indent=1)
        print(f"VERIFY: {ok}/{len(self.reader.tensors)} BYTE-EXACT"
              + (f"  FAILED: {bad[:5]}" if bad else "  [ALL EXACT]"))
        return res


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else ""
    out = sys.argv[2] if len(sys.argv) > 2 else ""
    mode = sys.argv[3] if len(sys.argv) > 3 else "all"
    assert model and out, "usage: codec_native.py <in.gguf> <pack_dir> [write|verify|all]"
    t0 = time.time()
    p = NativePack(out, model)
    if mode in ("all", "write"):
        p.write()
    if mode in ("all", "verify"):
        p.load_index()
        p.verify()
    print(f"total {time.time()-t0:.0f}s")
