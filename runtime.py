"""MORPH v2 — runtime engine: a faithful, streaming reimplementation of the
Qwen3.5-MoE (qwen3_5_moe_text) forward pass over safetensors.

Memory-first design (4 GB RAM budget, CPU-only):
  - embedding table (248320 x 2048) NEVER fully materialized: prompt rows are
    streamed on demand via get_rows, and logits are computed only for the
    requested positions (greedy decode needs just the last row)
  - backbone tensors load per layer (float32) with a small LRU
  - routed experts load lazily per (layer, expert): raw BF16 from the
    original file, or dequantized MXFP4 from a MORPH bundle

Math follows transformers 5.27.1 modeling_qwen3_5_moe.py (validated against
it on a tiny checkpoint: max logit diff 4.3e-7, greedy ids identical):
  - RMSNorm zero-centered: (x_norm * (1 + w)) computed in float32
  - full attention: gated (q_proj viewed [T, nq, 2*hd] chunks into q and
    per-head gate; output scaled by sigmoid(gate)), q/k RMSNorm on head_dim,
    partial RoPE (duplicated-halves cos layout, pairs (i, i+rot/2))
  - GDN linear attention: silu-activated causal conv1d (k=4, grouped),
    l2-normalized q/k (q additionally / sqrt(k_head_dim)), decay
    g = -exp(A_log) * softplus(a + dt_bias), gated delta rule
    (decay -> delta = (v - S^T k) beta -> S += k delta^T -> out = q S),
    gated RMSNorm on v-dim (w * x_norm * silu(z)), out_proj
  - MoE: softmax router (fp32) -> top-12 renormalized weights; shared
    expert (inter 32) with sigmoid gate; routed experts silu(gate) * up
    then down, accumulated per token
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

EPS = 1e-6
F32 = np.float32


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x / (1.0 + np.exp(-x))


def rms_norm(x, w, eps=EPS):
    xf = x.astype(np.float32)
    inv = 1.0 / np.sqrt((xf * xf).mean(-1, keepdims=True) + eps)
    return (xf * inv * (1.0 + w)).astype(np.float32)


def l2norm(x, eps=EPS):
    inv = 1.0 / np.sqrt((x * x).sum(-1, keepdims=True) + eps)
    return (x * inv).astype(np.float32)


def softplus(x):
    return np.log1p(np.exp(-abs(x))) + np.maximum(x, 0)


# ------------------------------------------------------------------ RoPE ----


class Rope:
    """Partial RoPE with duplicated-halves cos layout (mrope text-only).

    rotary dims = head_dim * partial_rotary_factor; cos/sin per position are
    [c_0..c_{half-1}, c_0..c_{half-1}] and rotation pairs (i, i+half).
    """

    def __init__(self, head_dim, partial, theta, sections):
        self.rot = int(head_dim * partial)
        assert self.rot % 2 == 0
        self.half = self.rot // 2
        self.theta = theta
        self.sections = sections
        self._cache = {}

    def _cs(self, pos: int):
        if pos not in self._cache:
            freqs = self.theta ** (-np.arange(self.half, dtype=np.float64) / self.half)
            ang = pos * freqs
            c, s = np.cos(ang), np.sin(ang)
            self._cache[pos] = (
                np.concatenate([c, c]).astype(np.float32),
                np.concatenate([s, s]).astype(np.float32),
            )
        return self._cache[pos]

    def apply(self, q, k, pos: int):
        # q, k: [heads, head_dim]; rot dims use duplicated cos layout
        c, s = self._cs(pos)
        r = self.rot
        q1, q2 = q[..., : r // 2], q[..., r // 2 : r]
        k1, k2 = k[..., : r // 2], k[..., r // 2 : r]
        qr = np.concatenate([q1 * c[: r // 2] - q2 * s[: r // 2],
                             q1 * s[: r // 2] + q2 * c[: r // 2]], axis=-1)
        kr = np.concatenate([k1 * c[: r // 2] - k2 * s[: r // 2],
                             k1 * s[: r // 2] + k2 * c[: r // 2]], axis=-1)
        return (
            np.concatenate([qr, q[..., r:]], axis=-1).astype(np.float32),
            np.concatenate([kr, k[..., r:]], axis=-1).astype(np.float32),
        )


# --------------------------------------------------------------- engine ----


class Engine:
    def __init__(self, model_dir: str, bundle=None, cache_layers=1, topk=None,
                 weights: str = "lossless",
                 pack_dir: str = "/home/z/my-project/morph_out/lossless"):
        """weights:
          'lossless'    (DEFAULT, torch-free) exact BF16 weights decoded from
                        the bit-plane lossless.pack via the fast chunked kernel
          'raw'         original safetensors via TensorStore (requires torch)
          bundle!=None  legacy lossy MXFP4 path (requires torch); pass
                        weights='raw' explicitly to use it
        """
        if weights == "lossless":
            from codec_lossless import LosslessStore
            self.store = LosslessStore(pack_dir, model_dir)
        else:
            from morph_common import TensorStore
            self.store = TensorStore(model_dir)
        self.P = "model.language_model" if any(
            k.startswith("model.language_model.") for k in self.store.keys
        ) else "model"
        self.bundle = bundle  # (layer, expert) -> {"gate","up","down"} enc dicts
        self.layer_cache = OrderedDict()
        self.cache_layers = cache_layers
        self.lru_stats = {"hits": 0, "misses": 0, "expert_loads": 0}

        self.cfg = json.load(open(os.path.join(model_dir, "config.json")))
        c = self.cfg
        self.n_layers = c["num_hidden_layers"]
        self.layer_types = c["layer_types"]
        self.hidden = c["hidden_size"]
        self.n_experts = c["num_experts"]
        self.topk = topk or c["num_experts_per_tok"]
        self.moe_inter = c["moe_intermediate_size"]
        self.n_heads = c["num_attention_heads"]
        self.n_kv = c["num_key_value_heads"]
        self.head_dim = c["head_dim"]
        self.gdn_kh = c.get("linear_num_key_heads")
        self.gdn_vh = c.get("linear_num_value_heads")
        self.gdn_kd = c["linear_key_head_dim"]
        self.gdn_vd = c["linear_value_head_dim"]
        self.gdn_conv = c["linear_conv_kernel_dim"]
        rp = c.get("rope_parameters", {}) or {}
        self.rope = Rope(
            self.head_dim,
            rp.get("partial_rotary_factor", 1.0),
            rp.get("rope_theta", 10000.0),
            rp.get("mrope_section", [0, 0, 0]),
        )
        self.final_w = None
        self.embed_key = f"{self.P}.embed_tokens.weight"

    # ----------------------------------------------------- weight loading

    def _layer(self, L: int) -> dict:
        if L in self.layer_cache:
            self.lru_stats["hits"] += 1
            return self.layer_cache[L]
        self.lru_stats["misses"] += 1
        P, S = self.P, self.store
        g = {
            "input_layernorm": S.get(f"{P}.layers.{L}.input_layernorm.weight"),
            "post_attention_layernorm": S.get(f"{P}.layers.{L}.post_attention_layernorm.weight"),
            "router": S.get(f"{P}.layers.{L}.mlp.gate.weight"),
            "shared_gate": S.get(f"{P}.layers.{L}.mlp.shared_expert.gate_proj.weight"),
            "shared_up": S.get(f"{P}.layers.{L}.mlp.shared_expert.up_proj.weight"),
            "shared_down": S.get(f"{P}.layers.{L}.mlp.shared_expert.down_proj.weight"),
            "shared_expert_gate": S.get(f"{P}.layers.{L}.mlp.shared_expert_gate.weight").ravel(),
            "layer_type": self.layer_types[L],
        }
        if g["layer_type"] == "full_attention":
            g["q_proj"] = S.get(f"{P}.layers.{L}.self_attn.q_proj.weight")
            g["k_proj"] = S.get(f"{P}.layers.{L}.self_attn.k_proj.weight")
            g["v_proj"] = S.get(f"{P}.layers.{L}.self_attn.v_proj.weight")
            g["o_proj"] = S.get(f"{P}.layers.{L}.self_attn.o_proj.weight")
            g["q_norm"] = S.get(f"{P}.layers.{L}.self_attn.q_norm.weight")
            g["k_norm"] = S.get(f"{P}.layers.{L}.self_attn.k_norm.weight")
        else:
            g["in_proj_qkv"] = S.get(f"{P}.layers.{L}.linear_attn.in_proj_qkv.weight")
            g["in_proj_z"] = S.get(f"{P}.layers.{L}.linear_attn.in_proj_z.weight")
            g["in_proj_b"] = S.get(f"{P}.layers.{L}.linear_attn.in_proj_b.weight")
            g["in_proj_a"] = S.get(f"{P}.layers.{L}.linear_attn.in_proj_a.weight")
            g["conv"] = S.get(f"{P}.layers.{L}.linear_attn.conv1d.weight")
            g["A_log"] = S.get(f"{P}.layers.{L}.linear_attn.A_log")
            g["dt_bias"] = S.get(f"{P}.layers.{L}.linear_attn.dt_bias")
            g["norm"] = S.get(f"{P}.layers.{L}.linear_attn.norm.weight")
            g["out_proj"] = S.get(f"{P}.layers.{L}.linear_attn.out_proj.weight")
        while len(self.layer_cache) >= self.cache_layers:
            self.layer_cache.popitem(last=False)
        self.layer_cache[L] = g
        return g

    def get_expert(self, L: int, E: int) -> dict:
        self.lru_stats["expert_loads"] += 1
        if self.bundle is not None and (L, E) in self.bundle:
            from code_tables import decode_tensor_weights

            b = self.bundle[(L, E)]
            return {
                "gate": decode_tensor_weights(b["gate"]),
                "up": decode_tensor_weights(b["up"]),
                "down": decode_tensor_weights(b["down"]),
            }
        P = self.P
        return {
            "gate": self.store.get(f"{P}.layers.{L}.mlp.experts.{E}.gate_proj.weight"),
            "up": self.store.get(f"{P}.layers.{L}.mlp.experts.{E}.up_proj.weight"),
            "down": self.store.get(f"{P}.layers.{L}.mlp.experts.{E}.down_proj.weight"),
        }

    # ------------------------------------------------------- sub-modules

    def _full_attention(self, h, W, cache=None, pos0=0):
        """h: [T, H]. Gated attention, returns [T, H].

        q_proj out viewed [T, nq, 2*hd]; chunk(2, -1): q = first hd dims of
        each head, gate = second hd dims (validated per-head split).
        """
        T, H = h.shape
        nq, nk, hd = self.n_heads, self.n_kv, self.head_dim
        qg = (h @ W["q_proj"].T).reshape(T, nq, 2 * hd)
        q, gate = qg[:, :, :hd], qg[:, :, hd:]
        k = (h @ W["k_proj"].T).reshape(T, nk, hd)
        v = (h @ W["v_proj"].T).reshape(T, nk, hd)
        q = rms_norm(q, W["q_norm"])
        k = rms_norm(k, W["k_norm"])
        qs, ks = [], []
        for t in range(T):
            qn, kn = self.rope.apply(q[t], k[t], pos0 + t)
            qs.append(qn)
            ks.append(kn)
        q, k = np.stack(qs), np.stack(ks)
        if cache is not None:
            if "k" in cache:
                k = np.concatenate([cache["k"], k], axis=0)
                v = np.concatenate([cache["v"], v], axis=0)
            cache["k"], cache["v"] = k.copy(), v.copy()
        S = k.shape[0]
        rep = nq // nk
        k_exp = np.repeat(k, rep, axis=1)  # [S, nq, hd]
        v_exp = np.repeat(v, rep, axis=1)
        scores = np.einsum("tqh,sqh->qts", q, k_exp, dtype=np.float32) / np.float32(math.sqrt(hd))
        causal = np.arange(T)[:, None] >= np.arange(S)[None, :]  # [T, S]
        scores = np.where(causal[None, :, :], scores, -np.inf)
        attn = softmax(scores, axis=-1)
        out = np.einsum("qts,sqh->tqh", attn, v_exp, dtype=np.float32).reshape(T, nq * hd)
        out = out * sigmoid(gate.reshape(T, nq * hd))
        return out @ W["o_proj"].T

    def _gdn(self, h, W, state=None):
        """Gated delta rule linear attention. h: [T,H] -> ([T,H], S)."""
        T, H = h.shape
        kh, vh = self.gdn_kh, self.gdn_vh
        hkd, hvd = self.gdn_kd, self.gdn_vd
        kdim, vdim = kh * hkd, vh * hvd
        conv_dim = kdim * 2 + vdim
        ks = self.gdn_conv

        qkv = h @ W["in_proj_qkv"].T
        z = (h @ W["in_proj_z"].T).reshape(T, vh, hvd)
        b = h @ W["in_proj_b"].T
        a = h @ W["in_proj_a"].T

        # causal depthwise conv (groups=C, kernel ks, pad ks-1) + silu
        cw = W["conv"].reshape(conv_dim, ks)
        xq = np.ascontiguousarray(qkv.T)  # [C, T]
        y = np.zeros_like(xq)
        for k in range(ks):
            shift = (ks - 1) - k
            if shift == 0:
                y += cw[:, k][:, None] * xq
            else:
                y[:, shift:] += cw[:, k][:, None] * xq[:, :-shift]
        y = (y / (1.0 + np.exp(-y))).astype(np.float32)  # silu
        q, k, v = np.split(y.T, [kdim, 2 * kdim], axis=-1)
        q = l2norm(q.reshape(T, kh, hkd))
        k = l2norm(k.reshape(T, kh, hkd))
        v = v.reshape(T, vh, hvd)
        beta = sigmoid(b)  # [T, vh]
        g = -np.exp(W["A_log"]) * softplus(a + W["dt_bias"])  # [T, vh]

        if kh != vh:  # group q/k heads onto value heads
            rep = vh // kh
            q = np.repeat(q, rep, axis=1)
            k = np.repeat(k, rep, axis=1)
        q = (q / np.float32(math.sqrt(hkd))).astype(np.float32)

        S = np.zeros((vh, hkd, hvd), dtype=np.float32) if state is None else state
        out = np.empty((T, vh, hvd), dtype=np.float32)
        for t in range(T):
            decay = np.exp(g[t])
            bt = beta[t]
            for i in range(vh):
                qh, kh_, vh_ = q[t, i], k[t, i], v[t, i]
                Si = S[i]
                Si *= decay[i]
                kv_mem = Si.T @ kh_  # [hvd]
                delta = (vh_ - kv_mem) * bt[i]
                Si += np.outer(kh_, delta)
                out[t, i] = qh @ Si
        # gated RMSNorm (v-dim): x_norm * weight * silu(z), all in fp32
        out2 = out.reshape(-1, hvd)
        z2 = z.reshape(-1, hvd)
        xf = out2
        var = 1.0 / np.sqrt((xf * xf).mean(-1, keepdims=True) + EPS)
        xn = xf * var
        xn = (W["norm"].astype(np.float32) * xn).astype(np.float32)
        xn = xn * (z2 * sigmoid(z2))  # silu(z)
        xn = xn.reshape(T, vdim)
        return (xn @ W["out_proj"].T).astype(np.float32), S

    def _moe(self, h, W, L: int):
        T, H = h.shape
        sh = silu(h @ W["shared_gate"].T) * (h @ W["shared_up"].T)
        sh = sh @ W["shared_down"].T
        sh = sh * sigmoid(h @ W["shared_expert_gate"])[:, None]

        logits = (h @ W["router"].T).astype(np.float64)
        probs = softmax(logits, axis=-1)
        # top-k (values, indices) as torch.topk: sorted desc, stable
        part = np.argpartition(-probs, self.topk - 1, axis=1)[:, : self.topk]
        idx = np.empty((T, self.topk), dtype=np.int64)
        wts = np.empty((T, self.topk), dtype=np.float64)
        for t in range(T):
            sel = part[t]
            order = np.argsort(-probs[t, sel], kind="stable")
            idx[t] = sel[order]
            wts[t] = probs[t, sel[order]]
        wts = wts / wts.sum(axis=1, keepdims=True)

        out = np.zeros((T, H), dtype=np.float32)
        for e in range(self.n_experts):
            tok = np.flatnonzero((idx == e).any(axis=1))
            if tok.size == 0:
                continue
            ex = self.get_expert(L, e)
            x = h[tok]
            act = silu(x @ ex["gate"].T) * (x @ ex["up"].T)
            o = act @ ex["down"].T
            for j, t in enumerate(tok):
                pos = np.flatnonzero(idx[t] == e)[0]
                out[t] += np.float32(wts[t, pos]) * o[j]
        return (out + sh).astype(np.float32)

    # ------------------------------------------------------------- forward

    def forward(self, token_ids, states=None, want_logits=True, logits_pos=None):
        """Returns (logits, states). logits are [len(want) or T, vocab].

        logits_pos: list of positions to compute logits for (default: last
        position only when decoding; all positions when want_logits=True and
        logits_pos is None => all).
        """
        if states is None:
            states = {}
        pos0 = states.get("pos", 0)
        T = len(token_ids)
        rows = self.store.get_rows(self.embed_key, list(token_ids))
        h = rows.astype(np.float32)  # [T, H]
        for L in range(self.n_layers):
            W = self._layer(L)
            x = rms_norm(h, W["input_layernorm"])
            if W["layer_type"] == "full_attention":
                cache = states.setdefault(("attn", L), {})
                att = self._full_attention(x, W, cache=cache, pos0=pos0)
            else:
                S = states.get(("gdn", L))
                att, S2 = self._gdn(x, W, state=S)
                states[("gdn", L)] = S2
            h = (h + att).astype(np.float32)
            x = rms_norm(h, W["post_attention_layernorm"])
            h = (h + self._moe(x, W, L)).astype(np.float32)
        states["pos"] = pos0 + T
        if not want_logits:
            return None, states
        # final norm + lm head rows for requested positions only
        h = rms_norm(h, self._final_w())
        if logits_pos is None:
            logits_pos = [T - 1]
        sel = h[[p for p in logits_pos]]
        # lm head is tied to embeddings: logits = sel @ E^T computed per row
        # via a matmul against the full E would need E in RAM — instead use
        # get_rows over the whole vocab in chunks is too slow; we materialize
        # E once (bf16 1GB) and compute in chunks, or stream. For greedy
        # decoding we only need argmax: compute logits row by row.
        logits = self._lm_logits(sel)
        return logits, states

    def _final_w(self):
        if self.final_w is None:
            self.final_w = self.store.get(f"{self.P}.norm.weight")
        return self.final_w

    def _lm_logits(self, sel: np.ndarray) -> np.ndarray:
        """Compute logits rows against the tied embedding in chunks.

        Works with TensorStore (safetensors slice) or BundleStore (decode
        the coded embedding chunk by chunk — no raw matrix anywhere).
        """
        N = self.store.shape(self.embed_key)[0]
        out = np.empty((sel.shape[0], N), dtype=np.float32)
        step = 8192
        if hasattr(self.store, "handles"):
            import torch

            sl = self.store.handles[self.embed_key].get_slice(self.embed_key)
            for start in range(0, N, step):
                end = min(start + step, N)
                chunk = sl[start:end].to(torch.float32).numpy()  # [chunk, H]
                out[:, start:end] = sel @ chunk.T
        else:
            for start in range(0, N, step):
                end = min(start + step, N)
                chunk = self.store.get_rows(self.embed_key, list(range(start, end)))
                out[:, start:end] = sel @ chunk.T
        return out


def load_tokenizer(model_dir: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir)


def greedy_generate(engine: Engine, tok, prompt: str, max_new: int = 32):
    ids = tok(prompt)["input_ids"]
    states = {}
    logits, states = engine.forward(ids, states=states)
    gen = []
    t_last = None
    import time

    for i in range(max_new):
        if logits is not None:
            nxt = int(np.argmax(logits[-1]))
        gen.append(nxt)
        t0 = time.time()
        logits, states = engine.forward([nxt], states=states, want_logits=True)
        t_last = time.time() - t0
    return tok.decode(gen), gen


if __name__ == "__main__":
    MDIR = "/home/z/my-project/models/qwen35-2b-moe-abliterated"
    tok = load_tokenizer(MDIR)
    eng = Engine(MDIR, cache_layers=1)
    text, ids = greedy_generate(eng, tok, "The capital of France is", max_new=24)
    print("OUTPUT:", text)
