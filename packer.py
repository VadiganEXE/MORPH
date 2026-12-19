"""MORPH v2 — packer: build compressed bundles and verify bit-exactness.

A bundle = one .npz per (budget tier) containing, for every compressed
expert, the code-table streams (per-code method + buffers + scales) and,
for kept experts, nothing (they stay in the original safetensors).

Layout per expert (three projections):
  f"L{L}_E{E}_gate_codes"  : packed raw4 or empty (tables path)
  per-code streams are serialized into a single bytes blob via
  serialize_enc(); scales stream included.

Verify stage decodes every expert back to codes and compares with a fresh
quantization of the source weights (bit-exact requirement).
"""
from __future__ import annotations

import io
import json
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from code_tables import decode_tensor_codes, decode_tensor_weights, encode_tensor  # noqa
from morph_common import TensorStore, load_config, quantize_mxfp4, save_json  # noqa

OUT = "/home/z/my-project/morph_out"
DL = "/home/z/my-project/download"


def serialize_enc(enc: dict) -> bytes:
    """Pack an encode_tensor dict into one blob (JSON header + arrays)."""
    meta = {
        "shape": enc["shape"],
        "n": enc["n"],
        "ncols": enc["ncols"],
        "scales_meth": enc["scales_meth"],
        "raw4": enc["raw4_buf"] is not None,
        "per_code": [
            {"code": pc["code"], "method": pc["method"], "bytes": pc["bytes"]}
            for pc in enc["per_code"]
        ],
    }
    header = json.dumps(meta).encode()
    parts = [len(header).to_bytes(4, "little"), header]
    for pc in enc["per_code"]:
        parts.append(len(pc["buf"]).to_bytes(4, "little"))
        parts.append(pc["buf"])
    parts.append(len(enc["scales_buf"]).to_bytes(4, "little"))
    parts.append(enc["scales_buf"])
    if enc["raw4_buf"] is not None:
        parts.append(len(enc["raw4_buf"]).to_bytes(4, "little"))
        parts.append(enc["raw4_buf"])
    return b"".join(parts)


def deserialize_enc(blob: bytes) -> dict:
    p = 0
    nlen = int.from_bytes(blob[p : p + 4], "little"); p += 4
    meta = json.loads(blob[p : p + nlen]); p += nlen
    per_code = []
    for m in meta["per_code"]:
        ln = int.from_bytes(blob[p : p + 4], "little"); p += 4
        per_code.append({"code": m["code"], "method": m["method"], "buf": blob[p : p + ln], "bytes": m["bytes"]})
        p += ln
    ln = int.from_bytes(blob[p : p + 4], "little"); p += 4
    scales_buf = blob[p : p + ln]; p += ln
    raw4_buf = None
    if meta["raw4"]:
        ln = int.from_bytes(blob[p : p + 4], "little"); p += 4
        raw4_buf = blob[p : p + ln]; p += ln
    return {
        "shape": meta["shape"], "n": meta["n"], "ncols": meta["ncols"],
        "scales_meth": meta["scales_meth"], "scales_buf": scales_buf,
        "raw4_buf": raw4_buf, "per_code": per_code,
        "scales_bytes": len(scales_buf),
        "codes_bytes": sum(pc["bytes"] for pc in per_code) if raw4_buf is None else len(raw4_buf),
        "bf16_bytes": meta["n"] * 2,
    }


def build_bundle(budget: float, plan: dict, store: TensorStore, P: str, out_path: str):
    n_bytes = 0
    n_exact = 0
    n_experts = 0
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_STORED) as zf:
        for key, compress in plan.items():
            L, E = (int(x) for x in key.split(","))
            if not compress:
                continue
            n_experts += 1
            for proj in ("gate", "up", "down"):
                w = store.get(f"{P}.layers.{L}.mlp.experts.{E}.{proj}_proj.weight")
                enc = encode_tensor(w)
                blob = serialize_enc(enc)
                zf.writestr(f"L{L}_E{E}_{proj}", blob)
                n_bytes += len(blob)
                # verify bit-exact
                codes, _ = quantize_mxfp4(w)
                rec = deserialize_enc(blob)
                if np.array_equal(codes, decode_tensor_codes(rec)):
                    n_exact += 1
                else:
                    print(f"EXACTNESS FAIL at L{L} E{E} {proj}")
        zf.writestr("meta.json", json.dumps({"budget": budget, "n_experts": n_experts}))
    return {"budget": budget, "n_experts": n_experts, "bundle_bytes": n_bytes, "projections_exact": n_exact, "projections_total": n_experts * 3}


def main():
    cfg = load_config()
    MDIR = cfg["model"]["path"]
    store = TensorStore(MDIR)
    P = "model.language_model" if any(
        k.startswith("model.language_model.") for k in store.keys
    ) else "model"
    alloc = json.load(open(os.path.join(OUT, "allocation.json")))
    os.makedirs(DL, exist_ok=True)
    summary = {}
    for b, res in alloc.items():
        plan = res["plan"]
        out_path = os.path.join(DL, f"morph_bundle_{int(float(b)*100)}.zip")
        r = build_bundle(float(b), plan, store, P, out_path)
        r["file"] = out_path
        summary[b] = r
        print(f"budget {b}: experts={r['n_experts']} bundle={r['bundle_bytes']/1e6:.1f} MB exact={r['projections_exact']}/{r['projections_total']}")
    save_json(os.path.join(OUT, "bundles.json"), summary)


if __name__ == "__main__":
    main()
