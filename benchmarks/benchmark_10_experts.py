#!/usr/bin/env python3
"""Synthetic 10-matrix size benchmark; not a real Kimi checkpoint test."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morph_rules import baseline_size, decode_bundle, encode_bundle, encode_expert


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=3072)
    parser.add_argument("--cols", type=int, default=3584)
    parser.add_argument("--experts", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--patterned", action="store_true",
                        help="synthetic periodic positive control, not model data")
    args = parser.parse_args()
    if min(args.rows, args.cols, args.experts) <= 0:
        parser.error("dimensions and expert count must be positive")

    rng = random.Random(args.seed)
    records = {}
    originals = {}
    baseline = 0
    started = time.perf_counter()
    n = args.rows * args.cols
    for e in range(args.experts):
        if args.patterned:
            codes = bytes(((r % 4) * 4 + (c % 4)) for r in range(args.rows)
                          for c in range(args.cols))
            mutable = bytearray(codes)
            for _ in range(max(1, n // 100)):
                mutable[rng.randrange(n)] = rng.randrange(16)
            codes = bytes(mutable)
        else:
            codes = bytes(rng.randrange(16) for _ in range(n))
        scales = bytes(rng.randrange(256) for _ in range((n + 31) // 32))
        name = f"expert_{e:02d}"
        originals[name] = (codes, scales)
        records[name] = encode_expert(codes, args.rows, args.cols, scales)
        baseline += baseline_size(codes, scales)

    blob = encode_bundle(records)
    decoded = decode_bundle(blob)
    for name, expected in originals.items():
        if decoded[name] != expected:
            raise SystemExit(f"exact reconstruction failed: {name}")
    elapsed = time.perf_counter() - started
    result = {
        "dataset": "synthetic_patterned" if args.patterned else "synthetic_uniform_random",
        "experts": args.experts,
        "shape": [args.rows, args.cols],
        "baseline_bytes_including_scales": baseline,
        "morph_bundle_bytes": len(blob),
        "ratio_morph_over_baseline": len(blob) / baseline,
        "savings_percent": (1 - len(blob) / baseline) * 100,
        "exact_round_trip": True,
        "elapsed_seconds": round(elapsed, 3),
        "warning": "Synthetic data only; not evidence about Kimi checkpoint weights.",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
