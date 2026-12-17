#!/usr/bin/env python3
"""Small reproducible MORPH positional-codec benchmark.

Run: python benchmarks/benchmark_positional.py
This benchmark is synthetic; it validates the integer positional codec, not
real model checkpoints or floating-point weight symbolization.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morph_positional import decode_tensor, encode_tensor, native_integer_size


def report(name: str, values: list[int], rows: int, cols: int) -> None:
    encoded = encode_tensor(values, rows, cols)
    decoded, got_rows, got_cols, metadata = decode_tensor(encoded)
    exact = decoded == values and (got_rows, got_cols) == (rows, cols)
    baseline = native_integer_size(values)
    ratio = len(encoded) / baseline
    print(
        f"{name}: shape={rows}x{cols} values={len(set(values))} "
        f"baseline={baseline:,} encoded={len(encoded):,} "
        f"ratio={ratio:.4f} savings={(1-ratio)*100:.2f}% exact={exact}"
    )
    if not exact:
        raise SystemExit(f"{name}: exact reconstruction failed")


def main() -> None:
    rows, cols = 256, 320
    checkerboard = [
        (r + c) & 1
        for r in range(rows)
        for c in range(cols)
    ]
    checkerboard[17 * cols + 23] = 9
    checkerboard[31 * cols + 40] = -4
    report("periodic-with-exceptions", checkerboard, rows, cols)

    rng = random.Random(20261217)
    random_values = [rng.randrange(-5, 6) for _ in range(rows * cols)]
    report("random-11-symbol", random_values, rows, cols)

    # Sparse, wide-range symbols exercise the adaptive table count.
    sparse_values = [0] * (rows * cols)
    for _ in range(300):
        sparse_values[rng.randrange(len(sparse_values))] = rng.randrange(-100, 101)
    report("sparse-wide-range", sparse_values, rows, cols)


if __name__ == "__main__":
    main()
