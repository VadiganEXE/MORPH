"""MORPH lossless codec — bit-plane coordinate tables, ZERO quantization.

Every BF16 weight is split into 16 one-bit coordinate planes (each weight
occupies exactly 1 bit per plane). Each plane is entropy-coded (zstd) when
that pays; flat planes compress to almost nothing. Per tensor the codec picks
the SMALLEST of {bit-plane split, whole-tensor zstd, raw} so output is never
meaningfully larger than the input.

Decode is provably lossless: reconstructed bytes are compared byte-for-byte
against the original BF16 checkpoint bytes for EVERY tensor.

No torch required: raw mmap over safetensors (8-byte LE header length +
JSON header + data).

Record layouts (little-endian):
  strategy 0 RAW_WHOLE   : u8 0 | u32 len | payload
  strategy 1 ZSTD_WHOLE  : u8 1 | u32 len | zstd(raw bytes)
  strategy 2 PLANES      : u8 2 | u32 n_words | 16 x (u8 method, u32 len) | payloads
                           (method 0 = RAW plane, 1 = ZSTD plane)
"""
from __future__ import annotations

import json
import mmap
import os
import struct

import numpy as np
import zstandard as zstd

ZSTD_PLANE = 3    # fast level for per-plane coding
ZSTD_WHOLE = 9    # higher level for the whole-tensor fallback
CHUNK_WORDS = 1 << 26  # decode in 64M-word blocks (128 MB) to bound RAM

HDR_PLANES = 1 + 4 + 16 * 5
HDR_SMALL = 1 + 4


def family_of(name: str) -> str:
    if "embed_tokens" in name:
        return "embeddings(tied lm_head)"
    if ".mlp.experts." in name:
        return "routed_experts"
    if "shared_expert" in name:
        return "shared_expert"
    if "mlp.gate" in name:
        return "router_gate"
    if ".linear_attn." in name:
        return "gdn_linear_attn"
    if ".self_attn." in name:
        return "softmax_attention"
    if "norm" in name.lower():
        return "norms"
    return "other"


class RawSafeStore:
    """Torch-free streaming reader over safetensors (mmap, one tensor at a time)."""

    def __init__(self, model_dir: str):
        import glob
        self.files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        assert self.files, f"no safetensors in {model_dir}"
        self._maps = []
        self.meta = {}
        for fi, path in enumerate(self.files):
            f = open(path, "rb")
            m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._maps.append((f, m))
            (hlen,) = struct.unpack("<Q", m[:8])
            hdr = json.loads(m[8:8 + hlen])
            base = 8 + hlen
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                self.meta[k] = (fi, base + v["data_offsets"][0],
                                base + v["data_offsets"][1], v["dtype"], tuple(v["shape"]))
        self.keys = sorted(self.meta)

    def shape(self, key):
        return self.meta[key][4]

    def nbytes(self, key):
        _, s, e, _, _ = self.meta[key]
        return e - s

    def raw_bytes(self, key) -> bytes:
        fi, s, e, _, _ = self.meta[key]
        return bytes(self._maps[fi][1][s:e])

    def raw_view(self, key):
        """Zero-copy memoryview of the original bytes."""
        fi, s, e, _, _ = self.meta[key]
        return memoryview(self._maps[fi][1])[s:e]


# --------------------------------------------------------------- bit planes

EXTRACT_CHUNK = 1 << 22  # 4M words per chunk during plane extraction


def extract_plane(raw: bytes, i: int, out: np.ndarray) -> np.ndarray:
    """Packed bit-plane i (bit i of each LE uint16) written into `out`
    (uint8 array of ceil(n/8)); chunked so temporaries stay ~4 MB."""
    n_words = len(raw) // 2
    u8 = np.frombuffer(raw, dtype=np.uint8)
    side = u8[0::2] if i < 8 else u8[1::2]
    bit = np.uint8(i % 8)
    w = 0
    while w < n_words:
        b = min(w + EXTRACT_CHUNK, n_words)
        # align chunk end down to a multiple of 8 words (except the final
        # chunk, which carries the ragged remainder itself)
        end = b
        if end < n_words:
            end = b - (b % 8)
        seg = side[w:end]
        bits = np.packbits((seg >> bit) & np.uint8(1))
        n_bytes = (end - w + 7) // 8
        out[w // 8: w // 8 + n_bytes] = bits[:n_bytes]
        w = end
    return out


def extract_planes(raw: bytes) -> list[bytes]:
    """16 packed bit-planes of the LE bf16 stream. Plane i = bit i of uint16."""
    n_words = len(raw) // 2
    packed_len = (n_words + 7) // 8
    out = []
    for i in range(16):
        buf = np.zeros(packed_len, dtype=np.uint8)
        extract_plane(raw, i, buf)
        out.append(buf.tobytes())
    return out


def _combine_block(planes: list[np.ndarray], a: int, b: int) -> bytes:
    """Reconstruct words [a, b) from the packed planes. a, b must be multiples
    of 8 so plane byte offsets are exact."""
    lo = np.zeros(b - a, dtype=np.uint8)
    hi = np.zeros(b - a, dtype=np.uint8)
    for i, p in enumerate(planes):
        bits = np.unpackbits(p, count=b - a).astype(np.uint8)
        if i < 8:
            lo |= bits << np.uint8(i)
        else:
            hi |= bits << np.uint8(i - 8)
    out = np.empty(2 * (b - a), dtype=np.uint8)
    out[0::2], out[1::2] = lo, hi
    return out.tobytes()





# --------------------------------------------------------------- per-tensor

SEG_WORDS = 48 * 1024 * 1024  # segment size for big tensors (96 MiB of BF16)
BIG_SEG_MIN = 2 * SEG_WORDS   # tensors above this get segmented records


def encode_tensor(raw: bytes, big_mb: int = 64):
    """Returns (record, stats). Never quantizes: every candidate is reversible.
    Tensors larger than BIG_SEG_MIN are stored as SEGMENTS: a list of
    self-contained sub-records, so decoding holds only one ~96 MiB segment
    plus its planes at any time (memory-bounded for any tensor size)."""
    n_words = len(raw) // 2
    if len(raw) > BIG_SEG_MIN:
        n_seg = (n_words + SEG_WORDS - 1) // SEG_WORDS
        rec = bytearray()
        rec.append(3)
        rec += struct.pack("<III", n_words, n_seg, SEG_WORDS)
        seg_sizes = []
        for si in range(n_seg):
            a = si * SEG_WORDS
            b = min(a + SEG_WORDS, n_words)
            seg_raw = raw[2 * a: 2 * b]
            sub, _ = _encode_single(seg_raw, big_mb)
            rec += sub
            seg_sizes.append(len(sub))
            del seg_raw, sub
        stats = {"strategy": "segments", "bytes": len(rec),
                 "n_seg": n_seg, "seg_bytes": seg_sizes}
        return bytes(rec), stats
    return _encode_single(raw, big_mb)


def _encode_single(raw: bytes, big_mb: int = 64):
    """Single-tensor record (no segmentation). Memory-bounded: planes are
    extracted chunk-wise; for big tensors the whole-zstd candidate is skipped
    when planes are already clearly winning."""
    n_words = len(raw) // 2
    cctx_p = zstd.ZstdCompressor(level=ZSTD_PLANE)

    big = len(raw) > big_mb * 1024 * 1024

    # candidate A: bit-plane split (one plane in RAM at a time)
    plane_meta, plane_payloads = [], []
    packed_len = (n_words + 7) // 8
    for i in range(16):
        buf = np.zeros(packed_len, dtype=np.uint8)
        extract_plane(raw, i, buf)
        p = buf.tobytes()
        del buf
        comp = cctx_p.compress(p)
        if len(comp) < len(p):
            plane_meta.append((1, len(comp)))
            plane_payloads.append(comp)
        else:
            plane_meta.append((0, len(p)))
            plane_payloads.append(p)
        del p
    plane_total = HDR_PLANES + sum(m[1] for m in plane_meta)

    if big and plane_total < 0.85 * len(raw):
        # planes are the clear winner; skip the expensive whole-zstd candidate
        rec = bytearray(HDR_PLANES)
        rec[0] = 2
        rec[1:5] = struct.pack("<I", n_words)
        o = 5
        for method, ln in plane_meta:
            rec[o:o + 5] = struct.pack("<BI", method, ln)
            o += 5
        for p in plane_payloads:
            rec += p
        stats = {"strategy": "planes", "bytes": len(rec),
                 "plane_bytes": [m[1] for m in plane_meta]}
        return bytes(rec), stats

    # candidate B: whole-tensor zstd
    whole = zstd.ZstdCompressor(level=ZSTD_WHOLE).compress(raw)
    whole_total = HDR_SMALL + len(whole)

    # candidate C: raw
    raw_total = HDR_SMALL + len(raw)

    if plane_total <= whole_total and plane_total <= raw_total:
        rec = bytearray(HDR_PLANES)
        rec[0] = 2
        rec[1:5] = struct.pack("<I", n_words)
        o = 5
        for method, ln in plane_meta:
            rec[o:o + 5] = struct.pack("<BI", method, ln)
            o += 5
        for p in plane_payloads:
            rec += p
        stats = {"strategy": "planes", "bytes": len(rec),
                 "plane_bytes": [m[1] for m in plane_meta]}
    elif whole_total < raw_total:
        rec = struct.pack("<BI", 1, len(whole)) + whole
        stats = {"strategy": "zstd_whole", "bytes": len(rec)}
    else:
        rec = struct.pack("<BI", 0, len(raw)) + raw
        stats = {"strategy": "raw_whole", "bytes": len(rec)}
    return bytes(rec), stats


class _PlaneReader:
    """Random-access plane decompressor for one PLANES record."""

    def __init__(self, buf, offset: int):
        (self.n_words,) = struct.unpack_from("<I", buf, offset)
        metas = [struct.unpack_from("<BI", buf, offset + 4 + 5 * i) for i in range(16)]
        self.methods = [m[0] for m in metas]
        self.lens = [m[1] for m in metas]
        self.starts = []
        o = offset + 4 + 80
        for ln in self.lens:
            self.starts.append(o)
            o += ln
        self.end = o
        self.buf = buf
        self._cache = {}

    def plane(self, i: int) -> np.ndarray:
        if i not in self._cache:
            s, ln, meth = self.starts[i], self.lens[i], self.methods[i]
            chunk = self.buf[s:s + ln]
            if meth == 1:
                data = zstd.ZstdDecompressor().decompress(
                    bytes(chunk), max_output_size=1 << 34)
            else:
                data = bytes(chunk)
            self._cache[i] = np.frombuffer(data, dtype=np.uint8)
        return self._cache[i]


def record_len(buf, off: int = 0) -> int:
    """Byte length of the record starting at `off` (self-describing)."""
    strategy = buf[off]
    if strategy == 0 or strategy == 1:
        (ln,) = struct.unpack_from("<I", buf, off + 1)
        return 5 + ln
    if strategy == 2:
        metas = [struct.unpack_from("<BI", buf, off + 5 + 5 * i) for i in range(16)]
        return 85 + sum(m[1] for m in metas)
    # strategy 3: segments
    n_words, n_seg, seg_words = struct.unpack_from("<III", buf, off + 1)
    o = 13
    for _ in range(n_seg):
        o += record_len(buf, o)
    return o


def iter_decoded_blocks(buf, block_words: int = CHUNK_WORDS):
    """Yield exact original byte blocks of a record, one memory-bounded block
    at a time. Each yielded value: (byte_offset_in_tensor, bytes)."""
    strategy = buf[0]
    if strategy == 0:
        (ln,) = struct.unpack_from("<I", buf, 1)
        data = buf[5:5 + ln]
        yield 0, bytes(data)
        return
    if strategy == 1:
        (ln,) = struct.unpack_from("<I", buf, 1)
        data = zstd.ZstdDecompressor().decompress(bytes(buf[5:5 + ln]),
                                                  max_output_size=1 << 34)
        yield 0, data
        return
    if strategy == 3:
        off = 0
        for si, seg_words, sub in iter_segments(buf):
            for _, block in iter_decoded_blocks(sub, block_words):
                yield off, block
                off += len(block)
        return
    pr = _PlaneReader(buf, 1)
    n_words, w = pr.n_words, 0
    # keep blocks byte-aligned in the packed planes (multiple of 8 words)
    step = block_words - (block_words % 8)
    if step <= 0:
        step = 8
    while w < n_words:
        a, b = w, min(w + step, n_words)
        b8 = min(((b + 7) // 8) * 8, ((n_words + 7) // 8) * 8)
        planes = [pr.plane(i)[a // 8: b8 // 8] for i in range(16)]
        block = _combine_block(planes, 0, b8 - a)
        need = 2 * (b - a)
        yield 2 * a, block[:need]
        w = b


def iter_segments(buf):
    """For a SEGMENTS record: yield (seg_index, seg_words_in_this_segment,
    sub_record_memoryview). Caller decodes each sub-record independently."""
    n_words, n_seg, seg_words = struct.unpack_from("<III", buf, 1)
    o = 13
    for si in range(n_seg):
        ln = record_len(buf, o)
        a = si * seg_words
        b = min(a + seg_words, n_words)
        yield si, b - a, buf[o:o + ln]
        o += ln


def decode_tensor(buf) -> bytes:
    """Full exact reconstruction of the original byte string."""
    out = bytearray()
    for _, block in iter_decoded_blocks(buf):
        out += block
    return bytes(out)


# --------------------------------------------------------------- pack-level

class LosslessPack:
    """Write/read the whole-checkpoint lossless pack."""

    def __init__(self, out_dir: str, model_dir: str):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.pack_path = os.path.join(out_dir, "lossless.pack")
        self.index_path = os.path.join(out_dir, "index.json")
        self.store = RawSafeStore(model_dir)

    def write(self, log_every: int = 250) -> dict:
        idx, fam = {}, {}
        with open(self.pack_path, "wb") as pk:
            off = 0
            for ti, key in enumerate(self.store.keys):
                raw = self.store.raw_bytes(key)
                rec, stats = encode_tensor(raw)
                pk.write(rec)
                fam_ = family_of(key)
                idx[key] = {"family": fam_, "shape": list(self.store.shape(key)),
                            "bf16_bytes": len(raw), "offset": off, **stats}
                e = fam.setdefault(fam_, [0, 0])
                e[0] += len(raw)
                e[1] += len(rec)
                off += len(rec)
                if ti % log_every == 0:
                    print(f"  [{ti+1}/{len(self.store.keys)}] {key[:62]:<62} "
                          f"{stats['strategy']:<10} {stats['bytes']:>10,} / {len(raw):>10,}",
                          flush=True)
                del raw, rec
        tot_bf16 = sum(v[0] for v in fam.values())
        tot_packed = sum(v[1] for v in fam.values())
        summary = {
            "model": "luvette/Qwen3.5-2B-MoE-A1.3B-abliterated",
            "codec": "lossless bit-plane coordinate tables (no quantization)",
            "n_tensors": len(idx),
            "total_bf16_bytes": tot_bf16,
            "total_packed_bytes": tot_packed,
            "ratio": tot_packed / tot_bf16,
            "families": {k: {"bf16_bytes": v[0], "packed_bytes": v[1],
                             "ratio": v[1] / v[0]} for k, v in fam.items()},
        }
        json.dump(summary, open(os.path.join(self.out_dir, "summary.json"), "w"), indent=1)
        json.dump(idx, open(self.index_path, "w"))
        print(f"PACKED {len(idx)} tensors: {tot_packed:,} B of {tot_bf16:,} B "
              f"({tot_packed / tot_bf16:.4f}) -> {self.pack_path}")
        return summary

    def load_index(self):
        self.index = json.load(open(self.index_path))
        self._pk = open(self.pack_path, "rb")
        self._map = mmap.mmap(self._pk.fileno(), 0, access=mmap.ACCESS_READ)

    def record(self, key) -> memoryview:
        e = self.index[key]
        return memoryview(self._map)[e["offset"]:e["offset"] + e["bytes"]]

    def exact_bytes(self, key) -> bytes:
        return decode_tensor(self.record(key))

    def verify(self, log_every: int = 400) -> dict:
        """Streaming byte-equality sweep over every tensor vs the checkpoint."""
        ok, bad = 0, []
        for ti, key in enumerate(self.store.keys):
            orig = self.store.raw_view(key)
            good = True
            for off, block in iter_decoded_blocks(self.record(key)):
                if bytes(orig[off:off + len(block)]) != block:
                    good = False
                    break
            if good:
                ok += 1
            else:
                bad.append(key)
            if ti % log_every == 0:
                print(f"  verify [{ti+1}/{len(self.store.keys)}] ok={ok}", flush=True)
        res = {"ok": ok, "bad": bad, "n": len(self.store.keys)}
        json.dump(res, open(os.path.join(self.out_dir, "verify.json"), "w"), indent=1)
        print(f"VERIFY: {ok}/{len(self.store.keys)} tensors byte-exact"
              + (f"  FAILED: {bad[:5]}" if bad else "  [ALL EXACT]"))
        return res


# ------------------------------------------------------------- runtime store

def _bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    """Exact BF16 -> float32 widening (append 16 zero bits)."""
    u8 = np.frombuffer(raw, dtype=np.uint8)
    w32 = (u8[0::2].astype(np.uint32) | (u8[1::2].astype(np.uint32) << 8)) << 16
    return w32.view(np.float32)


class LosslessStore:
    """Drop-in replacement for TensorStore serving EXACT weights decoded from
    lossless.pack (fast chunked plane reconstruction + LRU byte cache).
    Big (segmented) tensors are served per ~96 MiB segment so peak decode RAM
    is bounded regardless of tensor size. Torch-free; runtime default."""

    def __init__(self, pack_dir: str, model_dir: str, cache_mb: int = 1400):
        self.pack_dir = pack_dir
        self.pack = LosslessPack(pack_dir, model_dir)
        self.pack.load_index()
        self.keys = list(self.pack.index.keys())
        self.shapes = {k: tuple(v["shape"]) for k, v in self.pack.index.items()}
        self._seg_info = {k: (v.get("strategy") == "segments") for k, v in self.pack.index.items()}
        self._seg_layout = {}
        for k, seg in self._seg_info.items():
            if seg:
                n_words, n_seg, seg_words = struct.unpack_from(
                    "<III", self.pack.record(k), 1)
                self._seg_layout[k] = seg_words
        self._cache = {}          # (key) or (key, seg_idx) -> bytes
        self._order = []          # LRU order
        self._cache_bytes = 0
        self.cache_limit = cache_mb * 1024 * 1024
        self.stats = {"decodes": 0, "hits": 0, "bytes_served": 0}

    def shape(self, key):
        return self.shapes[key]

    def _cache_put(self, ck, raw):
        self._cache[ck] = raw
        self._order.append(ck)
        self._cache_bytes += len(raw)
        while self._cache_bytes > self.cache_limit and len(self._order) > 1:
            victim = self._order[0]
            self._order.pop(0)
            self._cache_bytes -= len(self._cache.pop(victim))

    def _cache_get(self, ck):
        if ck in self._cache:
            self.stats["hits"] += 1
            self._order.remove(ck)
            self._order.append(ck)
            return True, self._cache[ck]
        return False, None

    def _raw(self, key) -> bytes:
        """Full original bytes of a NON-segmented tensor (asserts small)."""
        hit, raw = self._cache_get(key)
        if hit:
            return raw
        raw = self.pack.exact_bytes(key)
        self.stats["decodes"] += 1
        self._cache_put(key, raw)
        return raw

    def _seg_raw(self, key: str, si: int, seg_map: dict) -> bytes:
        """Original bytes of segment si of a segmented tensor (LRU-cached)."""
        ck = (key, si)
        hit, raw = self._cache_get(ck)
        if hit:
            return raw
        if si in seg_map:
            sub = seg_map[si]
        else:
            for sj, w, sub_ in iter_segments(self.pack.record(key)):
                seg_map[sj] = sub_
                if sj == si:
                    sub = sub_
        raw = decode_tensor(sub)
        self.stats["decodes"] += 1
        self._cache_put(ck, raw)
        return raw

    def get(self, key) -> np.ndarray:
        """Exact weights as float32 ndarray (original shape). NOTE: do not call
        this on huge tensors (the float32 copy is 2x the BF16 size) — use
        get_rows; the engine only uses get_rows for the big tied embedding."""
        shp = self.shapes[key]
        if self._seg_info[key]:
            total_words = int(np.prod(shp))
            out = bytearray(2 * total_words)
            filled = 0
            seg_map = {}
            for si, _w, sub in iter_segments(self.pack.record(key)):
                seg_map[si] = sub
                raw = self._seg_raw(key, si, seg_map)
                out[filled:filled + len(raw)] = raw
                filled += len(raw)
            u8 = np.frombuffer(out, dtype=np.uint8)
            w32 = (u8[0::2].astype(np.uint32) | (u8[1::2].astype(np.uint32) << 8)) << 16
            return w32.view(np.float32).reshape(shp)
        raw = self._raw(key)
        self.stats["bytes_served"] += len(raw)
        return _bf16_bytes_to_f32(raw).reshape(shp).copy()

    def get_rows(self, key, rows) -> np.ndarray:
        """Arbitrary rows (any order, duplicates allowed) as float32 [n, H].

        Contiguous ascending ranges keep the fast span path (used by the
        tied-embedding logits sweep). Scattered ids (prompt embedding
        lookups) are gathered row-by-row, decoding only the segments that
        contain a requested row; a row straddling a segment boundary is
        stitched from the covering segments."""
        shp = self.shapes[key]
        H = shp[-1]
        n = len(rows)
        if n == 0:
            return np.empty((0, H), dtype=np.float32)
        r0, r1 = rows[0], rows[-1] + 1
        contiguous = n == r1 - r0 and all(rows[i] == r0 + i for i in range(n))
        if self._seg_info[key]:
            seg_words = self._seg_layout[key]
            if contiguous:
                out = np.empty((r1 - r0) * H, dtype=np.float32)
                seg_map = {}
                # segments covering [w0, w1)
                w0, w1 = r0 * H, r1 * H
                si0 = w0 // seg_words
                si1 = (w1 - 1) // seg_words
                for si in range(si0, si1 + 1):
                    sa = si * seg_words
                    raw = self._seg_raw(key, si, seg_map)
                    a = max(w0, sa)
                    b = min(w1, sa + len(raw) // 2)
                    sub = np.frombuffer(raw[(a - sa) * 2: (b - sa) * 2], dtype=np.uint8)
                    out[(a - w0) * H: (b - w0) * H] = _bf16_bytes_to_f32(sub.tobytes())
                    self.stats["bytes_served"] += (b - a) * 2
                return out.reshape(r1 - r0, H)
            # scattered rows: decode only the segments that contain them
            out = np.empty((n, H), dtype=np.float32)
            seg_map = {}
            for j, r in enumerate(rows):
                w0 = r * H
                w1 = w0 + H
                parts = []
                si = w0 // seg_words
                while True:
                    sa = si * seg_words
                    raw = self._seg_raw(key, si, seg_map)
                    a = max(w0, sa)
                    b = min(w1, sa + len(raw) // 2)
                    if b > a:
                        parts.append(raw[(a - sa) * 2: (b - sa) * 2])
                    if b >= w1:
                        break
                    si += 1
                self.stats["bytes_served"] += H * 2
                out[j] = _bf16_bytes_to_f32(b"".join(parts))
            return out
        raw = self._raw(key)
        out = np.empty((n, H), dtype=np.float32)
        for j, r in enumerate(rows):
            off = r * H * 2
            out[j] = _bf16_bytes_to_f32(raw[off:off + H * 2])
        self.stats["bytes_served"] += n * H * 2
        return out


if __name__ == "__main__":
    import sys
    model_dir = sys.argv[1] if len(sys.argv) > 1 else \
        "/home/z/my-project/models/qwen35-2b-moe-abliterated"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "/home/z/my-project/morph_out/lossless"
    mode = sys.argv[3] if len(sys.argv) > 3 else "all"
    p = LosslessPack(out_dir, model_dir)
    if mode in ("all", "write"):
        p.write()
    if mode in ("all", "verify"):
        p.load_index()
        p.verify()
