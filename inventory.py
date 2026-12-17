"""MORPH v2 — inventory: stream every tensor, classify, count bytes.

Output: morph_out/inventory.json with per-category bytes and a baseline
record. Runs in streaming mode (one tensor in RAM at a time).
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np

sys.path.insert(0, "/home/z/my-project/morph")
from morph_common import TensorStore, load_config, save_json  # noqa: E402

OUT_DIR = "/home/z/my-project/morph_out"


def main():
    cfg = load_config()
    store = TensorStore(cfg["model"]["path"])
    os.makedirs(OUT_DIR, exist_ok=True)

    cats = {}
    expert_pat = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")
    rows = []
    total = 0
    for k in sorted(store.keys):
        shape = store.shape(k)
        nbytes = int(np.prod(shape)) * 2  # bf16 on disk
        total += nbytes
        m = expert_pat.search(k)
        if m:
            cat = "routed_experts"
            sub = f"{m.group(3)}_proj"
        else:
            cat = "backbone"
            sub = "other"
        cats.setdefault(cat, {}).setdefault(sub, 0)
        cats[cat][sub] += nbytes
        rows.append({"key": k, "shape": list(shape), "bytes": nbytes, "cat": cat})

    routed = sum(cats.get("routed_experts", {}).values())
    backbone = sum(cats.get("backbone", {}).values())
    inv = {
        "model": cfg["model"]["name"],
        "total_bytes": total,
        "routed_expert_bytes": routed,
        "backbone_bytes": backbone,
        "categories": cats,
        "n_tensors": len(rows),
        "expert_tensor_keys": len([r for r in rows if r["cat"] == "routed_experts"]),
    }
    save_json(os.path.join(OUT_DIR, "inventory.json"), inv)
    print(f"total {total/1e9:.3f} GB | routed experts {routed/1e9:.3f} GB ({routed/total:.1%}) | backbone {backbone/1e9:.3f} GB")
    for cat, subs in cats.items():
        for sub, b in subs.items():
            print(f"  {cat}/{sub}: {b/1e6:.1f} MB")


if __name__ == "__main__":
    main()
