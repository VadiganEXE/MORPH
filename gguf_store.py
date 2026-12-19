"""GGUF input adapter for the MORPH v3 hybrid codec.

Presents a GGUF checkpoint (any llama.cpp quant, e.g. the community
mradermacher F16 / Q4_K_M GGUFs) to `codec_hybrid.HybridPack` as a
RawSafeStore-compatible store, so a stock GGUF "runs through the tool":

  - keys are the GGUF canonical tensor names (blk.N.attn_qkv.weight, ...)
  - raw_view(key) yields the DEQUANTIZED BF16 bytes of the tensor
    (F16/Q4_K/... -> F32 via gguf-py -> BF16, round-to-nearest-even)
  - shape(key) follows the numpy/PC order that gguf.GGUFReader exposes
    (same convention as HF tensors: shape[-1] is the contiguous dim)

The dequantize-then-BF16 step is deterministic: the same GGUF always yields
the same BF16 bytes, so codes-exact verification against this store is
meaningful. The BF16 rounding is the only lossy step and it is exactly the
precision convention the codec already uses for its input checkpoints.
"""
from __future__ import annotations

import numpy as np
import gguf


def f32_to_bf16_bytes(f32: np.ndarray, chunk: int = 8_000_000) -> bytes:
    """F32 -> BF16 bytes (top 16 bits, round-to-nearest-even).

    Chunked so peak temporaries stay ~32 MB even for 300M-element tensors
    (the unchunked version held 4 full-size u32 temporaries -> OOM on 4 GB).
    """
    f32 = np.ascontiguousarray(f32, dtype=np.float32).reshape(-1)
    out = np.empty(f32.size, dtype=np.uint16)
    for i in range(0, f32.size, chunk):
        u = f32[i:i + chunk].view(np.uint32)
        out[i:i + chunk] = ((u + np.uint32(0x7FFF)
                             + ((u >> np.uint32(16)) & np.uint32(1)))
                            & np.uint32(0xFFFF0000)) >> np.uint32(16)
    return out.tobytes()


def family_of_gguf(name: str) -> str:
    """Family classifier for GGUF canonical tensor names (qwen35moe layout).

    Mirrors codec_lossless.family_of for the HF naming, same family labels.
    """
    n = name.lower()
    if n.startswith("token_embd") or n.startswith("output.weight"):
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
    if (n.startswith("blk.") and (".attn_" in n or ".rope_freqs" in n)):
        return "softmax_attention"
    return "other"


class GGUFStore:
    """RawSafeStore-compatible store backed by a .gguf file."""

    def __init__(self, gguf_path: str):
        self.path = str(gguf_path)
        self.reader = gguf.GGUFReader(self.path, "r")
        self.meta = {}
        for t in self.reader.tensors:
            # ReaderTensor.shape is the RAW file dims (ne order: [ne0, ne1]);
            # the true numpy/PC layout is reversed — data.shape confirms it.
            # shape[-1] (contiguous dim) must be ne[0].
            shape = tuple(int(x) for x in reversed(t.shape))
            self.meta[t.name] = (t.tensor_type, shape, int(t.n_elements))
        self.keys = sorted(self.meta)
        self._cache = (None, None)                     # 1-tensor LRU

    # -------------------------------------------------- RawSafeStore API ----
    def shape(self, key):
        return self.meta[key][1]

    def nbytes(self, key):
        return self.meta[key][2] * 2                    # BF16 output bytes

    def family(self, key):
        return family_of_gguf(key)

    def _tensor(self, key):
        for t in self.reader.tensors:
            if t.name == key:
                return t
        raise KeyError(key)

    # dequantize -> BF16 in block-aligned row chunks: peak temporaries stay
    # ~64 MB even for 500M-element tensors (the one-shot dequantize of the
    # 508M-element token_embd needed 1.9 GB and OOM'd 4 GB hosts)
    CHUNK_ELEMS = 16_777_216          # 16M elements ~ 64 MB f32 temporaries

    def _bf16_bytes(self, key) -> bytes:
        """Dequantized BF16 bytes, produced in whole-ROW chunks.

        ReaderTensor.data is already a 2D view (rows x row_elems) for typed
        tensors and (rows x row_bytes) for quantized ones — chunks MUST be
        row slices (data[r:rk]), never byte-offset slices on axis 0.
        Peak temporaries stay ~64 MB even for 500M-element tensors.
        """
        import numpy as np
        t = self._tensor(key)
        qtype = t.tensor_type
        n_el = int(t.n_elements)
        shape = self.meta[key][1]                  # numpy order
        row = shape[-1] if shape else n_el          # contiguous dim (ne[0])
        if row <= 0 or n_el % row:
            row = n_el                              # 1D fallback
        rows = n_el // row
        out = bytearray(n_el * 2)
        ch_rows = max(1, self.CHUNK_ELEMS // row)

        if qtype == gguf.GGMLQuantizationType.F16:
            d = np.asarray(t.data).reshape(rows, row)
            for r in range(0, rows, ch_rows):
                rk = min(r + ch_rows, rows)
                out[2 * r * row:2 * rk * row] = \
                    f32_to_bf16_bytes(d[r:rk].astype(np.float32))
            return out
        if qtype == gguf.GGMLQuantizationType.F32:
            d = np.asarray(t.data).reshape(rows, row)
            for r in range(0, rows, ch_rows):
                rk = min(r + ch_rows, rows)
                out[2 * r * row:2 * rk * row] = \
                    f32_to_bf16_bytes(d[r:rk])
            return out
        if qtype == gguf.GGMLQuantizationType.BF16:
            # reader exposes BF16 as raw bytes: (rows, 2*row)
            d = np.asarray(t.data).reshape(rows, 2 * row) \
                if t.data.dtype == np.uint8 else np.asarray(t.data)
            for r in range(0, rows, ch_rows):
                rk = min(r + ch_rows, rows)
                u = d[r:rk].reshape(-1).view(np.uint16).astype(np.uint32)
                f32 = (u << np.uint32(16)).view(np.float32)
                out[2 * r * row:2 * rk * row] = f32_to_bf16_bytes(f32)
                del u, f32
            return out

        # quantized: chunk on whole rows so every chunk is block-aligned
        block, tsize = gguf.GGML_QUANT_SIZES[qtype]
        if row % block:
            # ragged rows: fall back to one-shot (small tensors only)
            f32 = gguf.dequantize(t.data, qtype)
            b = f32_to_bf16_bytes(f32)
            del f32
            return b
        row_bytes = row // block * tsize
        d = np.asarray(t.data).reshape(rows, row_bytes)
        for r in range(0, rows, ch_rows):
            rk = min(r + ch_rows, rows)
            f32 = gguf.dequantize(d[r:rk], qtype)
            out[2 * r * row:2 * rk * row] = f32_to_bf16_bytes(f32)
            del f32
        return out

    def raw_bytes(self, key) -> bytes:
        return bytes(self.raw_view(key))

    def raw_view(self, key) -> memoryview:
        """BF16 bytes of the dequantized tensor (cached for the current key)."""
        ck, cb = self._cache
        if ck == key:
            return memoryview(cb)
        b = self._bf16_bytes(key)
        self._cache = (key, b)
        return memoryview(b)
