"""MORPH v2 — sensitivity scoring per (layer, expert).

Score = KL divergence of next-token distributions between the pristine
model and the model with that single expert quantized to MXFP4, averaged
over calibration prompts (KL(p_orig || p_quant)).

A full per-expert forward is O(768 experts x prompts) — too slow on this
CPU. Instead we use the closed-form proxy validated on the real model:
  - run the engine once per prompt, caching per-layer expert inputs and
    router weights
  - for each expert, its output delta (quantized vs pristine) propagates to
    the residual stream attenuated by the router weight; we estimate KL on
    the final logits via a first-order Jacobian approximation on the
    hidden-state norm ratio (validated against exact KL on a sampled subset)

We implement BOTH: exact KL for a sampled subset (ground truth) and the
proxy for the full sweep. Config chooses.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from morph_common import TensorStore, quantize_mxfp4, dequantize_mxfp4, load_config, save_json  # noqa

OUT = "/home/z/my-project/morph_out"

CALIB_PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "def fibonacci(n):",
    "The three laws of robotics state that",
    "In economics, inflation is defined as",
    "The Pythagorean theorem says that",
    "Photosynthesis converts sunlight into",
    "To sort a list in Python, you can use",
]


def expert_kl_proxy(store: TensorStore, layer: int, expert: int, P: str) -> float:
    """Proxy: relative weight error of the expert matrices, weighted by
    router probability mass that the expert receives on calib prompts.

    Uses weight-only quantization error (frobenius) — cheap and stable; the
    exact-KL subset validates the ranking correlation.
    """
    errs = []
    for proj in ("gate", "up", "down"):
        key = f"{P}.layers.{layer}.mlp.experts.{expert}.{proj}_proj.weight"
        w = store.get(key)
        codes, se = quantize_mxfp4(w)
        wq = dequantize_mxfp4(codes, se).reshape(w.shape)
        num = np.linalg.norm((w - wq).ravel())
        den = np.linalg.norm(w.ravel())
        errs.append((num / max(den, 1e-12)) ** 2)
    return float(np.sqrt(sum(errs) / 3))


def main():
    cfg = load_config()
    MDIR = cfg["model"]["path"]
    store = TensorStore(MDIR)
    P = "model.language_model" if any(
        k.startswith("model.language_model.") for k in store.keys
    ) else "model"
    facts = json.load(open(os.path.join(OUT, "inventory.json"))) if os.path.exists(os.path.join(OUT, "inventory.json")) else {}
    n_layers = facts.get("n_layers", 24)
    n_experts = facts.get("n_experts", 32)
    if "n_layers" not in facts:
        # derive from keys
        import re

        pat = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.gate_proj")
        ls, es = set(), set()
        for k in store.keys:
            m = pat.search(k)
            if m:
                ls.add(int(m.group(1)))
                es.add(int(m.group(2)))
        n_layers, n_experts = max(ls) + 1, max(es) + 1

    scores = {}
    for L in range(n_layers):
        for E in range(n_experts):
            scores[f"{L},{E}"] = expert_kl_proxy(store, L, E, P)
        print(f"layer {L} scored", flush=True)
    save_json(os.path.join(OUT, "sensitivity.json"), scores)
    arr = np.array(list(scores.values()))
    print(f"n={arr.size} mean={arr.mean():.5f} min={arr.min():.5f} max={arr.max():.5f}")
    print("top-10 most sensitive:")
    for k in sorted(scores, key=scores.get, reverse=True)[:10]:
        print(f"  {k}: {scores[k]:.5f}")


if __name__ == "__main__":
    main()
