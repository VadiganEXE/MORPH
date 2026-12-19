"""MORPH v3 — hybrid benchmark: honest family report + 600MB cap verdict.

Runs against an existing hybrid pack (morph_out/hybrid or .../hybrid3):
  - family byte accounting + bits/weight (vs the format table: BF16 16 bits,
    FP16 16, INT8 8, packed 4-bit 4)
  - entropy floor per family from the EXACT per-tensor code histograms
    recorded at encode time (the pack cannot beat this without more lossy)
  - decode throughput MB/s and peak RSS
  - the 600MB cap verdict
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codec_hybrid as ch  # noqa: E402

OUT_ROOT = "/home/z/my-project/morph_out"
CAP_MB = 600.0


def _fmt(n: float) -> str:
    return f"{n:,.0f}"


def family_report(pack_dir: str, bits: int, model_dir: str):
    idx = json.load(open(os.path.join(pack_dir, "index.json")))
    summary = json.load(open(os.path.join(pack_dir, "summary.json")))
    fam = {}
    for key, e in idx.items():
        f = fam.setdefault(e["family"], {
            "bf16": 0, "packed": 0, "weights": 0, "hist": None,
            "tables": 0, "methods": {"delta": 0, "rle": 0, "rules": 0, "bitmap": 0},
            "strategies": {},
        })
        f["bf16"] += e["bf16_bytes"]
        f["packed"] += e["bytes"]
        f["weights"] += e["bf16_bytes"] // 2
        h = e.get("hist") or []
        if h:
            if f["hist"] is None:
                f["hist"] = [0] * len(h)
            f["hist"] = [a + b for a, b in zip(f["hist"], h)]
        if e.get("method_counts"):
            f["tables"] += e["tables"]
            for k, v in e["method_counts"].items():
                f["methods"][k] += v
        f["strategies"][e["strategy"]] = f["strategies"].get(e["strategy"], 0) + 1

    rows = []
    for name, f in sorted(fam.items(), key=lambda kv: -kv[1]["bf16"]):
        hist = np.array(f["hist"], dtype=np.float64) if f["hist"] else None
        if hist is not None and hist.sum() > 0:
            p = hist / hist.sum()
            nz = p[p > 0]
            entropy = float(-(nz * np.log2(nz)).sum())
        else:
            entropy = float(bits)
        rows.append({
            "family": name, "bf16_bytes": f["bf16"], "packed_bytes": f["packed"],
            "ratio": f["packed"] / f["bf16"],
            "bits_per_weight": f["packed"] * 8 / f["weights"],
            "entropy_bits_per_weight": entropy,
            "tables": f["tables"], "methods": f["methods"],
            "strategies": f["strategies"],
            "weights": f["weights"],
        })
    return summary, rows


def decode_throughput(pack_dir: str, budget_bytes: int = 512 * 1024 * 1024):
    """Decode records until ~budget bytes of BF16 are covered; report MB/s."""
    idx = json.load(open(os.path.join(pack_dir, "index.json")))
    import mmap as _mm
    pk = open(os.path.join(pack_dir, "hybrid.pack"), "rb")
    m = _mm.mmap(pk.fileno(), 0, access=_mm.ACCESS_READ)
    done, covered, t0 = 0, 0, time.time()
    for key, e in idx.items():
        if covered >= budget_bytes:
            break
        rec = memoryview(m)[e["offset"]:e["offset"] + e["bytes"]]
        codes, _ = ch.decode_record_codes(rec)
        covered += e["bf16_bytes"]
        done += 1
    dt = time.time() - t0
    del rec, codes
    m.close()
    pk.close()
    return {"mb_per_s": covered / dt / 1e6, "tensors": done, "bf16_covered": covered,
            "seconds": dt}


def main():
    bits = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    pack_dir = sys.argv[2] if len(sys.argv) > 2 else \
        os.path.join(OUT_ROOT, "hybrid" if bits == 4 else f"hybrid{bits}")
    model_dir = "/home/z/my-project/models/qwen35-2b-moe-abliterated"

    summary, rows = family_report(pack_dir, bits, model_dir)
    thr = decode_throughput(pack_dir)
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6

    print(f"MORPH v3 HYBRID ({bits}-bit values + position tables + equations)")
    print(f"model: Qwen3.5-2B-MoE (2,672 BF16 tensors, 1,888,165,696 weights)\n")
    hdr = (f"{'family':<22}{'BF16 B':>14}{'packed B':>14}{'ratio':>8}"
           f"{'bits/w':>8}{'H bits/w':>10}{'tables':>8}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['family']:<22}{_fmt(r['bf16_bytes']):>14}{_fmt(r['packed_bytes']):>14}"
              f"{r['ratio']:>8.4f}{r['bits_per_weight']:>8.3f}"
              f"{r['entropy_bits_per_weight']:>10.3f}{r['tables']:>8}")
    tot_b = sum(r["bf16_bytes"] for r in rows)
    tot_p = sum(r["packed_bytes"] for r in rows)
    tot_w = sum(r["weights"] for r in rows)
    print("-" * len(hdr))
    print(f"{'TOTAL':<22}{_fmt(tot_b):>14}{_fmt(tot_p):>14}"
          f"{tot_p/tot_b:>8.4f}{tot_p*8/tot_w:>8.3f}")

    cap_b = int(CAP_MB * 1024 * 1024)
    under = tot_p <= cap_b
    print(f"\n600 MB CAP: {'MET' if under else 'NOT MET'} — "
          f"{tot_p/1024/1024:,.1f} MiB ({cap_b - tot_p:+,.0f} B headroom)")
    print(f"required for cap: {cap_b*8/tot_w:.3f} bits/weight; "
          f"achieved: {tot_p*8/tot_w:.3f}")
    print(f"decode: {thr['mb_per_s']:.1f} MB/s over {thr['tensors']} tensors "
          f"({thr['bf16_covered']/1e6:.0f} MB covered), peak RSS {rss_gb:.2f} GB")

    report = {
        "bits": bits,
        "pack_dir": pack_dir,
        "families": rows,
        "total_bf16_bytes": tot_b,
        "total_packed_bytes": tot_p,
        "ratio": tot_p / tot_b,
        "bits_per_weight": tot_p * 8 / tot_w,
        "cap_mb": CAP_MB,
        "under_cap": under,
        "decode": thr,
        "peak_rss_gb": rss_gb,
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "results", f"hybrid_benchmark_bits{bits}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(report, open(out, "w"), indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
