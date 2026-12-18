"""Whole-model benchmark: baseline (TensorStore fp32) vs bundle (BundleStore).

Same fixed prompts; measures greedy agreement (fraction of identical
tokens in greedy outputs), tok/s, peak RSS. Everything in the bundle
engine comes from the code tables — no raw weight matrix is ever loaded.
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, "/home/z/my-project/morph")
from bundle_store import BundleStore  # noqa: E402
from morph_common import TensorStore  # noqa: E402
from runtime import Engine, greedy_generate, load_tokenizer  # noqa: E402

OUT = "/home/z/my-project/morph_out"
MDIR = "/home/z/my-project/models/qwen35-2b-moe-abliterated"
BIN = os.path.join(OUT, "morph_whole.bin")
MAN = os.path.join(OUT, "whole_model_manifest.json")

PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "def fibonacci(n):",
    "The three laws of robotics state that",
    "In economics, inflation is defined as",
    "The Pythagorean theorem says that",
]
MAX_NEW = 8


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def main():
    tok = load_tokenizer(MDIR)
    results = {}

    # --- baseline ---
    eng = Engine(MDIR, cache_layers=1)
    base_out, base_ids, base_meta = [], [], {}
    t0 = time.time()
    for p in PROMPTS:
        ids = tok(p)["input_ids"]
        txt, tids = greedy_generate(eng, tok, p, max_new=MAX_NEW)
        base_out.append(txt)
        base_ids.append(tids)
    base_meta["tok_s_est"] = len(PROMPTS) * MAX_NEW / (time.time() - t0)
    base_meta["rss_gb"] = rss_gb()
    results["baseline"] = {"outputs": base_out, **base_meta}
    print(f"[baseline] {base_meta['tok_s_est']:.3f} tok/s rss={base_meta['rss_gb']:.2f} GB", flush=True)
    del eng

    # --- bundle (all tables) ---
    bs = BundleStore(BIN, MAN, cache_max=64)
    eng = Engine.__new__(Engine)
    from runtime import Rope  # noqa: F401

    P = "model.language_model"
    eng.store = bs
    eng.P = P
    eng.bundle = None
    from collections import OrderedDict

    eng.layer_cache = OrderedDict()
    eng.cache_layers = 1
    eng.lru_stats = {"hits": 0, "misses": 0, "expert_loads": 0}
    eng.cfg = json.load(open(os.path.join(MDIR, "config.json")))
    c = eng.cfg
    eng.n_layers = c["num_hidden_layers"]
    eng.layer_types = c["layer_types"]
    eng.hidden = c["hidden_size"]
    eng.n_experts = c["num_experts"]
    eng.topk = c["num_experts_per_tok"]
    eng.moe_inter = c["moe_intermediate_size"]
    eng.n_heads = c["num_attention_heads"]
    eng.n_kv = c["num_key_value_heads"]
    eng.head_dim = c["head_dim"]
    eng.gdn_kh = c.get("linear_num_key_heads")
    eng.gdn_vh = c.get("linear_num_value_heads")
    eng.gdn_kd = c["linear_key_head_dim"]
    eng.gdn_vd = c["linear_value_head_dim"]
    eng.gdn_conv = c["linear_conv_kernel_dim"]
    rp = c.get("rope_parameters", {}) or {}
    eng.rope = Rope(c["head_dim"], rp.get("partial_rotary_factor", 1.0), rp.get("rope_theta", 10000.0), rp.get("mrope_section", [0, 0, 0]))
    eng.final_w = None
    eng.embed_key = f"{P}.embed_tokens.weight"

    morph_out, morph_ids = [], []
    t0 = time.time()
    for p in PROMPTS:
        txt, tids = greedy_generate(eng, tok, p, max_new=MAX_NEW)
        morph_out.append(txt)
        morph_ids.append(tids)
    dt = time.time() - t0
    agree = sum(1 for a, b in zip(base_out, morph_out) if a == b) / len(PROMPTS)
    tok_agree = 0
    tot = 0
    for ta, tb in zip(base_ids, morph_ids):
        for x, y in zip(ta, tb):
            tok_agree += int(x == y)
            tot += 1
    results["morph_whole"] = {
        "outputs": morph_out,
        "tok_s": len(PROMPTS) * MAX_NEW / dt,
        "rss_gb": rss_gb(),
        "greedy_agreement": agree,
        "token_agreement": tok_agree / max(tot, 1),
    }
    print(f"[morph_whole] {len(PROMPTS)*MAX_NEW/dt:.3f} tok/s rss={results['morph_whole']['rss_gb']:.2f} GB agree={agree:.2f} tok_agree={results['morph_whole']['token_agreement']:.2f}", flush=True)

    for i, p in enumerate(PROMPTS):
        print(f"  BASE: {base_out[i][:70]!r}")
        print(f"  MORPH: {morph_out[i][:70]!r}")

    json.dump(results, open(os.path.join(OUT, "benchmark_whole.json"), "w"), indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
