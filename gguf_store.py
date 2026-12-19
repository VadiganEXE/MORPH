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


def f32_to_bf16_bytes(f32: np.ndarray) -> bytes:
    """F32 -> BF16 bytes (top 16 bits, round-to-nearest-even)."""
    u = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1)))
         & np.uint32(0xFFFF0000)) >> np.uint32(16)
    return r.astype(np.uint16).tobytes()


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
            shape = tuple(int(x) for x in t.shape)     # numpy/PC order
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

    def _dequant_f32(self, key):
        for t in self.reader.tensors:
            if t.name == key:
                return gguf.dequantize(t.data, t.tensor_type)
        raise KeyError(key)

    def raw_bytes(self, key) -> bytes:
        return bytes(self.raw_view(key))

    def raw_view(self, key) -> memoryview:
        """BF16 bytes of the dequantized tensor (cached for the current key)."""
        ck, cb = self._cache
        if ck == key:
            return memoryview(cb)
        f32 = self._dequant_f32(key)
        b = f32_to_bf16_bytes(f32)
        del f32
        self._cache = (key, b)
        return memoryview(b)
