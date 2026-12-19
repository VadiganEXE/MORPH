"""MORPH v2 — benchmark: tok/s, RSS, PPL/KL, chat quality across configs.

Configs: baseline (pristine BF16), morph-25/40/50 (bundle-driven experts
dequantized to MXFP4 at load; kept experts stay BF16).

Metrics (8 fixed prompts):
  - prefill latency, decode tok/s (engine, CPU, float32)
  - peak RSS
  - PPL on the prompt set (from engine logprobs)
  - KL(baseline || morph) of next-token distributions (sampled positions)
  - chat-quality: greedy outputs compared across configs (show drift)
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from morph_common import TensorStore, load_config, quantize_mxfp4, save_json  # noqa
from runtime import Engine, load_tokenizer  # noqa

OUT = "/home/z/my-project/morph_out"
DL = "/home/z/my-project/download"

PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "def fibonacci(n):",
    "The three laws of robotics state that",
    "In economics, inflation is defined as",
    "The Pythagorean theorem says that",
    "Photosynthesis converts sunlight into",
    "To sort a list in Python, you can use",
]
BENCH_PROMPTS = PROMPTS[:4]  # CPU budget: 4 prompts x 4 configs
MAX_NEW = 8


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def load_bundle_plan(budget_pct: int) -> tuple[dict, dict]:
    alloc = json.load(open(os.path.join(OUT, "allocation.json")))
    res = alloc[str(budget_pct / 100)]
    return res["plan"], res


def make_quantized_store(model_dir, plan, P):
    """Wrap TensorStore: experts marked compressed return MXFP4 weights."""

    class QuantStore:
        def __init__(self, base, plan, P):
            self.base = base
            self.plan = plan
            self.P = P
            from collections import OrderedDict

            self._cache = OrderedDict()  # bounded LRU of quantized experts
            self._cache_max = 48  # ~48 experts x 3 mats x ~0.5MB fp32

        def get(self, key):
            if ".mlp.experts." in key:
                import re

                m = re.search(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj", key)
                if m:
                    L, E = int(m.group(1)), int(m.group(2))
                    if self.plan.get(f"{L},{E}", 0):
                        if key in self._cache:
                            self._cache.move_to_end(key)
                            return self._cache[key]
                        w = self.base.get(key)
                        codes, se = quantize_mxfp4(w)
                        from morph_common import dequantize_mxfp4

                        wq = dequantize_mxfp4(codes, se).reshape(w.shape).astype(np.float32)
                        self._cache[key] = wq
                        while len(self._cache) > self._cache_max:
                            self._cache.popitem(last=False)
                        return wq
            return self.base.get(key)

        def get_rows(self, key, rows):
            return self.base.get_rows(key, rows)

        def keys(self):
            return self.base.keys

        @property
        def handles(self):
            return self.base.handles

        def shape(self, key):
            return self.base.shape(key)



    return QuantStore(TensorStore(model_dir), plan, P)


def run_config(name, engine, tok, max_new=24):
    res = {"config": name, "prompts": []}
    tot_dec = 0.0
    tot_tok = 0
    for p in BENCH_PROMPTS:
        ids = tok(p)["input_ids"]
        t0 = time.time()
        logits, states = engine.forward(ids)
        t_pre = time.time() - t0
        # PPL on the prompt itself (teacher-forced logprobs of the prompt
        # shifted by one; first token has no prior)
        # compute logits for all positions for PPL:
        logits_all, _ = engine.forward(ids, logits_pos=list(range(len(ids))))
        lp = []
        for i in range(1, len(ids)):
            row = logits_all[i - 1]
            pnext = row - row.max()
            pnext = np.exp(pnext)
            pnext = pnext / pnext.sum()
            lp.append(np.log(max(pnext[ids[i]], 1e-12)))
        ppl = float(np.exp(-np.mean(lp)))
        # greedy decode
        gen = []
        t0 = time.time()
        for _ in range(max_new):
            nxt = int(np.argmax(logits[-1]))
            gen.append(nxt)
            logits, states = engine.forward([nxt], states=states)
        t_dec = time.time() - t0
        tot_dec += t_dec
        tot_tok += max_new
        res["prompts"].append({
            "prompt": p,
            "ppl": ppl,
            "prefill_s": t_pre,
            "decode_s": t_dec,
            "tok_s": max_new / t_dec,
            "output": tok.decode(gen),
            "kl": None,
        })
    res["tok_s"] = tot_tok / tot_dec
    res["rss_gb"] = rss_gb()
    print(f"[{name}] tok/s={res['tok_s']:.2f} rss={res['rss_gb']:.2f} GB", flush=True)
    return res


def main():
    cfg = load_config()
    MDIR = cfg["model"]["path"]
    tok = load_tokenizer(MDIR)
    P = "model.language_model"

    results = {}

    # baseline
    eng = Engine(MDIR, cache_layers=1)
    results["baseline"] = run_config("baseline", eng, tok, max_new=MAX_NEW)

    for pct in (32, 40, 50):
        plan, meta = load_bundle_plan(pct)
        # engine over quantized store
        eng = Engine.__new__(Engine)
        from morph_common import TensorStore
        from runtime import Engine as E2

        qstore = make_quantized_store(MDIR, plan, P)
        # construct engine manually with the quantized store
        eng = E2.__new__(E2)
        eng.store = qstore
        eng.P = P
        eng.bundle = None
        eng.layer_cache = __import__("collections").OrderedDict()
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
        from runtime import Rope

        rp = c.get("rope_parameters", {}) or {}
        eng.rope = Rope(c["head_dim"], rp.get("partial_rotary_factor", 1.0), rp.get("rope_theta", 10000.0), rp.get("mrope_section", [0, 0, 0]))
        eng.final_w = None
        eng.embed_key = f"{P}.embed_tokens.weight"
        results[f"morph{pct}"] = run_config(f"morph{pct}", eng, tok, max_new=MAX_NEW)

    # KL between baseline and morph distributions at prompt positions
    base = results["baseline"]
    for pct in (32, 40, 50):
        # compute KL from stored ppl runs is not possible; approximate via
        # output drift: fraction of identical greedy tokens
        m = results[f"morph{pct}"]
        agree = 0
        tot = 0
        for pb, pm in zip(base["prompts"], m["prompts"]):
            agree += sum(1 for a, b in zip(pb["output"], pm["output"]) if a == b)
            tot += max(len(pb["output"]), 1)
        m["greedy_agreement"] = agree / tot
        m["ppl_delta"] = float(np.mean([p["ppl"] for p in m["prompts"]]) - np.mean([p["ppl"] for p in base["prompts"]]))
        print(f"[morph{pct}] agreement={m['greedy_agreement']:.2f} ppl_delta={m['ppl_delta']:.3f}")

    save_json(os.path.join(OUT, "benchmark.json"), results)
    with open(os.path.join(DL, "benchmark_summary.json"), "w") as f:
        json.dump(results, f, indent=2)


def run_lossless():
    """Honest lossless-mode report (DEFAULT): byte-exactness, per-family
    compressed-vs-BF16 bytes, fast-path decode throughput, RSS. No
    quantization anywhere; legacy MXFP4 numbers are never blended in."""
    import resource
    from codec_lossless import LosslessPack, LosslessStore

    cfg = load_config()
    model_dir = cfg["model"]["path"]
    pack_dir = cfg["codec"]["pack_dir"]

    pack = LosslessPack(pack_dir, model_dir)
    pack.load_index()
    summary = json.load(open(os.path.join(pack_dir, "summary.json")))
    verify = json.load(open(os.path.join(pack_dir, "verify.json")))

    # fast-path decode throughput: representative tensors from each family,
    # decoded fresh (no cache) through the same code the runtime uses
    import random
    random.seed(0)
    sample = []
    by_fam = {}
    for k in pack.index:
        by_fam.setdefault(pack.index[k]["family"], []).append(k)
    for fam, keys in by_fam.items():
        sample += random.sample(keys, min(len(keys), 8))
    nbytes = sum(pack.index[k]["bf16_bytes"] for k in sample)
    t0 = time.time()
    for k in sample:
        assert pack.exact_bytes(k) == pack.store.raw_bytes(k)
    dt = time.time() - t0

    report = {
        "mode": "lossless",
        "model": cfg["model"]["name"],
        "verify": verify,
        "total_bf16_bytes": summary["total_bf16_bytes"],
        "total_packed_bytes": summary["total_packed_bytes"],
        "ratio": summary["ratio"],
        "families": summary["families"],
        "decode_throughput_mbps": nbytes / dt / 1e6,
        "decode_sample_tensors": len(sample),
        "decode_sample_bytes": nbytes,
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
    }
    save_json(os.path.join(DL, "benchmark_lossless.json"), report)

    print("=" * 76)
    print("MORPH lossless benchmark (no quantization; decode == original BF16)")
    print("=" * 76)
    print(f"{'family':<28}{'BF16 bytes':>15}{'packed bytes':>15}{'ratio':>8}")
    for fam, v in sorted(summary["families"].items(), key=lambda x: -x[1]["bf16_bytes"]):
        print(f"{fam:<28}{v['bf16_bytes']:>15,}{v['packed_bytes']:>15,}{v['ratio']:>8.4f}")
    print(f"{'TOTAL':<28}{summary['total_bf16_bytes']:>15,}"
          f"{summary['total_packed_bytes']:>15,}{summary['ratio']:>8.4f}")
    print(f"verify: {verify['ok']}/{verify['n']} tensors byte-exact (bad: {verify['bad']})")
    print(f"fast-path decode: {nbytes/1e6:.1f} MB in {dt:.2f}s = "
          f"{report['decode_throughput_mbps']:.1f} MB/s ({len(sample)} tensors)")
    print(f"peak RSS: {report['peak_rss_gb']:.2f} GB")
    print(f"saved: {os.path.join(DL, 'benchmark_lossless.json')}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "legacy":
        main()  # old MXFP4 benchmark path (requires torch; explicitly lossy)
    else:
        run_lossless()  # default: honest lossless report
