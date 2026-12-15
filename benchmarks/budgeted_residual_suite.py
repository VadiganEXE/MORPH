"""Budgeted low-rank + sparse-residual experiment.

The representation is W ~= U diag(S) Vh + R_sparse. The sparse residual
contains exactly the largest-magnitude 10% of elementwise approximation errors.
The remaining 90% are represented by the low-rank factors. This is deliberately
lossy; the benchmark rejects candidates whose relative output error exceeds 10%.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch


def timed(fn, repeats: int) -> float:
    fn()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) * 1000.0 / repeats


def csr_topk_residual(residual: torch.Tensor, fraction: float):
    """Store top-|error| residual entries as CSR, with int32 indices and FP16 values."""
    rows, cols = residual.shape
    count = max(1, min(residual.numel(), int(residual.numel() * fraction)))
    flat = residual.abs().flatten()
    selected = torch.topk(flat, count, sorted=False).indices
    row = torch.div(selected, cols, rounding_mode="floor")
    col = selected.remainder(cols)
    values = residual.flatten()[selected]
    order = torch.argsort(row * cols + col)
    row, col, values = row[order], col[order], values[order]
    row_counts = torch.bincount(row, minlength=rows)
    crow = torch.empty(rows + 1, dtype=torch.int32)
    crow[0] = 0
    crow[1:] = torch.cumsum(row_counts, dim=0).to(torch.int32)
    csr = torch.sparse_csr_tensor(
        crow, col.to(torch.int32), values.to(torch.float16),
        size=(rows, cols), dtype=torch.float16
    )
    stored_bytes = crow.numel() * 4 + col.numel() * 4 + values.numel() * 2
    return csr, stored_bytes, count


def run_one(weight: torch.Tensor, x: torch.Tensor, rank: int,
            residual_fraction: float, repeats: int):
    out_features, in_features = weight.shape
    # Fit in FP32, then quantize the actual stored factors before residual creation.
    u, s, vh = torch.svd_lowrank(weight.float(), q=rank, niter=4)
    u = u.to(torch.float16).contiguous()
    s = s.to(torch.float16).contiguous()
    vh = vh.to(torch.float16).contiguous()
    approx = (u.float() * s.float().unsqueeze(0)) @ vh.float()
    residual_dense = weight.float() - approx
    residual, residual_bytes, residual_count = csr_topk_residual(
        residual_dense, residual_fraction
    )

    def lowrank(inp):
        return ((inp.float() @ vh.float().T) * s.float()) @ u.float().T

    def correction(inp):
        return torch.sparse.mm(residual.float(), inp.float().T).T

    def hybrid(inp):
        return lowrank(inp) + correction(inp)

    def dense(inp):
        return inp.float() @ weight.float().T

    ref = dense(x)
    got = hybrid(x)
    output_error = float((got - ref).norm() / ref.norm().clamp_min(1e-30))
    dense_ms = timed(lambda: dense(x), repeats)
    lowrank_ms = timed(lambda: lowrank(x), repeats)
    sparse_ms = timed(lambda: correction(x), repeats)
    hybrid_ms = timed(lambda: hybrid(x), repeats)
    factor_bytes = (u.numel() + s.numel() + vh.numel()) * 2
    original_bytes = weight.numel() * 2
    total_bytes = factor_bytes + residual_bytes
    return {
        "rank": rank,
        "residual_fraction": residual_count / weight.numel(),
        "residual_count": residual_count,
        "relative_output_error": output_error,
        "passes_10pct_output_error_limit": output_error <= 0.10,
        "dense_ms": dense_ms,
        "lowrank_ms": lowrank_ms,
        "sparse_correction_ms": sparse_ms,
        "hybrid_ms": hybrid_ms,
        "hybrid_speedup": dense_ms / max(hybrid_ms, 1e-12),
        "factor_bytes": factor_bytes,
        "sparse_residual_bytes": residual_bytes,
        "total_bytes": total_bytes,
        "original_bytes": original_bytes,
        "storage_reduction": original_bytes / max(total_bytes, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=int, default=1024)
    ap.add_argument("--in-features", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    ap.add_argument("--residual-fraction", type=float, default=0.10)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--report", default="morph-budgeted-residual-results.json")
    args = ap.parse_args()
    if min(args.out, args.in_features, args.batch, args.repeats, args.threads) < 1:
        raise SystemExit("dimensions, batch, repeats, and threads must be positive")
    if not 0 < args.residual_fraction <= 1:
        raise SystemExit("residual fraction must be in (0, 1]")
    if any(r < 1 or r >= min(args.out, args.in_features) for r in args.ranks):
        raise SystemExit("each rank must be positive and smaller than both matrix dimensions")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    weight = (torch.randn(args.out, args.in_features) * 0.02).half().contiguous()
    x = torch.randn(args.batch, args.in_features, dtype=torch.float16)
    results = [
        run_one(weight, x, rank, args.residual_fraction, args.repeats)
        for rank in args.ranks
    ]
    passing = [r for r in results if r["passes_10pct_output_error_limit"]
               and r["total_bytes"] < r["original_bytes"]
               and r["hybrid_ms"] < r["dense_ms"]]
    best = min(passing, key=lambda r: r["total_bytes"]) if passing else None
    summary = {
        "experiment": "global low-rank representation plus top-magnitude sparse residual",
        "shape": list(weight.shape),
        "dtype": "float16",
        "batch": args.batch,
        "residual_budget": args.residual_fraction,
        "output_error_limit": 0.10,
        "synthetic_random_weights": True,
        "candidate_count": len(results),
        "passing_candidate_count": len(passing),
        "best_candidate": best,
        "results": results,
    }
    Path(args.report).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)


if __name__ == "__main__":
    main()
