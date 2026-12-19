"""MORPH v2 — inventory: stream every tensor, classify into the 7 real
tensor families, count bytes. Torch-free (raw safetensors mmap).

Output: morph_out/inventory.json with per-family bytes and tensor counts.
100% of checkpoint tensors are enumerated — nothing is lumped away.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E402
from codec_lossless import RawSafeStore, family_of  # noqa: E402

OUT_DIR = "/home/z/my-project/morph_out"
MODEL_DIR = "/home/z/my-project/models/qwen35-2b-moe-abliterated"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    store = RawSafeStore(MODEL_DIR)

    fam = {}
    rows = []
    total = 0
    for k in store.keys:
        b = store.nbytes(k)
        f = family_of(k)
        fam.setdefault(f, [0, 0])
        fam[f][0] += b
        fam[f][1] += 1
        total += b
        rows.append({"key": k, "shape": list(store.shape(k)), "bytes": b, "family": f})

    inv = {
        "model": "luvette/Qwen3.5-2B-MoE-A1.3B-abliterated",
        "total_bytes": total,
        "n_tensors": len(rows),
        "families": {k: {"bytes": v[0], "tensors": v[1]} for k, v in fam.items()},
    }
    json.dump(inv, open(os.path.join(OUT_DIR, "inventory.json"), "w"), indent=1)

    print(f"total {total:,} B ({total/2**30:.3f} GiB) across {len(rows)} tensors")
    for k, v in sorted(fam.items(), key=lambda x: -x[1][0]):
        print(f"  {k:<28} {v[0]:>13,} B  {v[1]:>5} tensors  {100*v[0]/total:>5.1f}%")


if __name__ == "__main__":
    main()
