"""MORPH v2 — BundleStore: decode-on-load over the whole-model bundle.

A drop-in TensorStore replacement reading morph_whole.bin + manifest.
get()/get_rows() dequantize per the manifest (3/4-bit codes + E8M0
scales); every matrix in the model comes out of the tables — the runtime
never touches a raw BF16 matrix. Small LRU on dequantized tensors keeps
re-decodes bounded for repeated access (router/embedding/norms).
"""
from __future__ import annotations

import json
import os

import numpy as np

from morph_common import dequantize_mxfp3, dequantize_mxfp4, packed3_decode
from code_tables import packed4_decode, rle_bytes_decode


class BundleStore:
    def __init__(self, bin_path: str, manifest_path: str, cache_max: int = 64):
        self.bin_path = bin_path
        self.manifest = json.load(open(manifest_path))
        self.tmap = {t["key"]: t for t in self.manifest["tensors"]}
        self.f = open(bin_path, "rb")
        self.shapes = {k: tuple(t["shape"]) for k, t in self.tmap.items()}
        self.keys = list(self.tmap)
        from collections import OrderedDict

        self._cache = OrderedDict()
        self._cache_max = cache_max

    def shape(self, key):
        return self.shapes[key]

    def _deq(self, t) -> np.ndarray:
        self.f.seek(t["codes_off"])
        codes_buf = self.f.read(t["codes_bytes"])
        self.f.seek(t["scales_off"])
        sbuf = self.f.read(t["scales_bytes"])
        if t["scales_meth"] == 1:
            sraw = rle_bytes_decode(sbuf)
        else:
            sraw = sbuf
        se = np.frombuffer(sraw, dtype=np.int8).astype(np.int64)
        if t["bits"] == 4:
            codes = packed4_decode(codes_buf, t["n"])
            return dequantize_mxfp4(codes, se)
        codes = packed3_decode(codes_buf, t["n"])
        return dequantize_mxfp3(codes, se)

    def get(self, key) -> np.ndarray:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        t = self.tmap[key]
        if t["bits"] == 0:
            self.f.seek(t["raw_off"])
            buf = self.f.read(t["raw_bytes"])
            return np.frombuffer(buf, dtype=np.float32).reshape(t["shape"]).copy()
        w = self._deq(t).reshape(t["shape"]).astype(np.float32)
        self._cache[key] = w
        while len(self._cache) > self._cache_max:
            self._cache.popitem(last=False)
        return w

    def get_rows(self, key, rows) -> np.ndarray:
        """Row slice of a coded matrix without decoding the whole tensor.

        For big matrices (the 248320-row embedding) we decode only the
        8192-row chunks the request touches. Because each chunk's element
        count is a multiple of 32, the packed-codes and block-scale streams
        concatenate losslessly: chunk j owns bytes
        [j*codes_chunk : (j+1)*codes_chunk) of the codes blob and scale
        blocks [j*sb : (j+1)*sb) of the decoded scale stream, where
        codes_chunk = ceil(chunk_elems*bits/8) and sb = chunk_elems/32.
        """
        t = self.tmap[key]
        if t["bits"] == 0 or len(t["shape"]) != 2:
            return self.get(key)[list(rows)]
        nrows, ncols = t["shape"]
        n = t["n"]
        rows = list(rows)
        if nrows <= 8192 * 2 or n <= 16_000_000:
            return self.get(key)[rows]
        EMBED_CHUNK = 8192
        chunk_elems = EMBED_CHUNK * ncols  # multiple of 32 and of 8
        codes_chunk = (chunk_elems * t["bits"] + 7) // 8
        sb = chunk_elems // 32  # scale blocks per chunk
        # decode full scale stream once (n/32 bytes RLE'd — small)
        sbuf = self._read_scales(t)
        if t["scales_meth"] == 1:
            se_all = np.frombuffer(rle_bytes_decode(sbuf), dtype=np.int8).astype(np.int64)
        else:
            se_all = np.frombuffer(sbuf, dtype=np.int8).astype(np.int64)
        out = np.empty((len(rows), ncols), dtype=np.float32)
        by_chunk = {}
        for i, r in enumerate(rows):
            by_chunk.setdefault(r // EMBED_CHUNK, []).append(i)
        for ci, idcs in by_chunk.items():
            rows_in_chunk = min(EMBED_CHUNK, nrows - ci * EMBED_CHUNK)  # ragged tail
            elems = rows_in_chunk * ncols
            codes_c = (elems * t["bits"] + 7) // 8
            self.f.seek(t["codes_off"] + ci * codes_chunk)
            codes_buf = self.f.read(codes_c)
            se = se_all[ci * sb : ci * sb + elems // 32]
            if t["bits"] == 4:
                codes = packed4_decode(codes_buf, elems)
                w = dequantize_mxfp4(codes, se).reshape(rows_in_chunk, ncols).astype(np.float32)
            else:
                codes = packed3_decode(codes_buf, elems)
                w = dequantize_mxfp3(codes, se).reshape(rows_in_chunk, ncols).astype(np.float32)
            for i in idcs:
                out[i] = w[rows[i] - ci * EMBED_CHUNK]
        return out

    def _read_scales(self, t) -> bytes:
        self.f.seek(t["scales_off"])
        return self.f.read(t["scales_bytes"])

    def close(self):
        self.f.close()
