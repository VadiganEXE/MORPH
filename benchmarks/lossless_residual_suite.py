"""Lossless-residual comparison of MORPH representations on identical 100 MB blocks.

# FP16 residual path: candidate data is retained only when exact reconstruction verifies.

Every candidate is evaluated as represented_part + exact_dense_residual.
No residual thresholding or discarded values are permitted. Synthetic only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from morph.coordinate import decompose_equation_cube, decompose_equation_table


OUT = 2048
IN_Y = 32
IN_W = 64
MATRICES_PER_BLOCK = 12
KINDS = (
    "gaussian", "truncated_gaussian", "heavy_tailed", "outlier_mixture",
    "low_rank_plus_noise", "separable_polynomial", "separable_plus_noise",
    "axis_correlated", "block_structured", "sparse_mixture",
)


def gen(shape, seed):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def make_weight(kind: str, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    shape = (OUT, IN_Y, IN_W)
    def normal(s):
        return torch.randn(s, generator=g)
    if kind == "gaussian":
        w = normal(shape)
    elif kind == "truncated_gaussian":
        w = normal(shape).clamp(-2.5, 2.5)
    elif kind == "heavy_tailed":
        den = torch.randn((3, *shape), generator=g).square().sum(0).div(3).sqrt().clamp_min(1e-5)
        w = normal(shape) / den
    elif kind == "outlier_mixture":
        w = normal(shape)
        mask = torch.rand(shape, generator=g) < .002
        w = torch.where(mask, normal(shape) * 8, w)
    elif kind == "low_rank_plus_noise":
        a, b = normal((OUT, 8)), normal((8, IN_Y * IN_W))
        w = ((a @ b).reshape(shape) / 8) + normal(shape) * .15
    elif kind in ("separable_polynomial", "separable_plus_noise"):
        x = torch.linspace(-1, 1, OUT)
        y = torch.linspace(-1, 1, IN_Y)
        z = torch.linspace(-1, 1, IN_W)
        a = 1 + .25*x + .1*x.square() - .04*x.pow(3)
        b = 1 - .3*y + .12*y.square()
        c = 1 + .2*z + .08*z.square() + .03*z.pow(3)
        w = a[:, None, None] * b[None, :, None] * c[None, None, :]
        if kind == "separable_plus_noise":
            w = w + normal(shape) * .02
    elif kind == "axis_correlated":
        a, b, c = (torch.cumsum(normal((n,)), 0) for n in (OUT, IN_Y, IN_W))
        a, b, c = ((v-v.mean()) / v.std().clamp_min(1e-6) for v in (a,b,c))
        w = a[:,None,None]*b[None,:,None]*c[None,None,:] + normal(shape)*.2
    elif kind == "block_structured":
        coarse = normal((OUT//32, 1, 1)) + normal((1, IN_Y//4, 1)) + normal((1,1,IN_W//8))
        w = coarse.repeat_interleave(32,0).repeat_interleave(4,1).repeat_interleave(8,2) + normal(shape)*.1
    elif kind == "sparse_mixture":
        mask = torch.rand(shape, generator=g) < .30
        w = torch.where(mask, normal(shape), torch.zeros(shape))
    else:
        raise ValueError(kind)
    return (w / w.square().mean().sqrt().clamp_min(1e-12) * .02).to(torch.float16).contiguous()


def timed(fn, repeats):
    for _ in range(2):
        fn()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter()-t0)*1000/repeats


def lowrank_factors(w: torch.Tensor, rank: int = 8):
    # Randomized truncated SVD; factors reproduce the rank-r approximation.
    # CPU QR (geqrf) does not support FP16. Compute randomized factors in FP32,
    # then store them at the benchmark's FP16 representation width.
    u, s, vh = torch.svd_lowrank(w.to(torch.float32), q=rank, niter=2)
    return u.to(torch.float16).contiguous(), s.to(torch.float16).contiguous(), vh.to(torch.float16).contiguous()


def run_candidate(name, represented_forward, represented_weight, representation_bytes, x, w, dense_ms, repeats):
    # Store the represented component and residual as FP16. Verify the actual
    # serialized-value reconstruction; if it fails, retain the complete source
    # matrix and disable the representation for this candidate.
    represented_weight = represented_weight.detach().to(dtype=torch.float16).contiguous()
    residual = (w.to(torch.float32) - represented_weight.to(torch.float32)).to(torch.float16)
    reconstructed = (represented_weight.to(torch.float32) + residual.to(torch.float32)).to(torch.float16)
    exact_weights = torch.equal(reconstructed, w)

    if not exact_weights:
        represented_bytes = 0
        residual = w
        represented_forward = lambda inp: torch.zeros(
            (inp.shape[0], OUT), dtype=w.dtype, device=inp.device
        )
    else:
        represented_bytes = int(representation_bytes)

    def composite():
        base = represented_forward(x)
        correction = F.linear(x.reshape(x.shape[0], -1), residual.reshape(OUT, -1))
        return base + correction

    ref = F.linear(x.reshape(x.shape[0], -1), w.reshape(OUT, -1))
    got = composite()
    err = float((got.to(torch.float32)-ref.to(torch.float32)).norm()
                / ref.to(torch.float32).norm().clamp_min(1e-30))
    residual_bytes = residual.numel() * residual.element_size()
    total_bytes = residual_bytes + represented_bytes
    composite_ms = timed(composite, repeats)
    original_bytes = w.numel() * w.element_size()
    return {
        "method": name,
        "dense_ms": dense_ms,
        "composite_ms": composite_ms,
        "speedup": dense_ms / max(composite_ms, 1e-12),
        "relative_output_error": err,
        "exact_weight_reconstruction": exact_weights,
        "fallback_to_original": not exact_weights,
        "residual_dtype": "float16",
        "residual_bytes": residual_bytes,
        "representation_bytes": represented_bytes,
        "total_stored_bytes": total_bytes,
        "original_bytes": original_bytes,
        "storage_reduction": original_bytes / max(total_bytes, 1),
    }


def main():
    global OUT, IN_Y, IN_W
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--matrices-per-block", type=int, default=2)
    ap.add_argument("--out", type=int, default=256)
    ap.add_argument("--in-y", type=int, default=8)
    ap.add_argument("--in-w", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--report", default="morph-lossless-residual-results.json")
    args = ap.parse_args()
    if min(args.blocks, args.matrices_per_block, args.out, args.in_y, args.in_w, args.batch, args.repeats, args.threads) < 1:
        raise SystemExit("All dimensions, counts, repeats, and thread counts must be positive.")
    OUT, IN_Y, IN_W = args.out, args.in_y, args.in_w
    torch.set_num_threads(args.threads)
    x = torch.randn(args.batch, IN_Y, IN_W, dtype=torch.float16)
    results = []
    for bi, kind in enumerate(KINDS):
        block_rows = []
        # A logical 100.66 MB block: twelve 2048x2048 FP16 matrices.
        block = torch.stack([make_weight(kind, 20261214 + bi*1009 + mi) for mi in range(args.matrices_per_block)])
        for mi, cube in enumerate(block):
            w2 = cube.reshape(OUT, IN_Y*IN_W)
            dense = lambda: F.linear(x.reshape(args.batch, -1), w2)
            dense_ms = timed(dense, args.repeats)
            candidates = []

            # 3-D polynomial equation, same mapping as prior experiment.
            layer3, rep3 = decompose_equation_cube(cube, degree_x=2, degree_y=2, degree_w=2)
            p3 = rep3.representation_parameters
            dense3 = layer3.dense_cube().detach()
            dense3._morph_representation_bytes = p3 * cube.element_size()
            candidates.append(run_candidate("3d_polynomial_d2", layer3, dense3, p3 * cube.element_size(), x, cube, dense_ms, args.repeats))

            # 2-D coordinate equation on the exact same flattened matrix.
            layer2, rep2 = decompose_equation_table(w2, degree_out=4, degree_in=4)
            dense2 = layer2.dense_weight().detach().reshape_as(cube)
            dense2._morph_representation_bytes = rep2.representation_parameters * cube.element_size()
            candidates.append(run_candidate("2d_coordinate_d4", lambda inp: layer2(inp.reshape(inp.shape[0], -1)), dense2, rep2.representation_parameters * cube.element_size(), x, cube, dense_ms, args.repeats))

            # Truncated low-rank factorization on the same matrix.
            u, s, v = lowrank_factors(w2, rank=8)
            # torch.svd_lowrank returns V as [in_features, rank], not Vh.
            # A ~= U @ diag(S) @ V.T; input projection is X @ V.
            approx = (u * s.unsqueeze(0)) @ v.T
            approx3 = approx.reshape_as(cube)
            svd_bytes = (u.numel() + s.numel() + v.numel()) * cube.element_size()
            def lowrank_forward(inp):
                z = (inp.reshape(inp.shape[0], -1) @ v) * s
                return z @ u.T
            candidates.append(run_candidate("low_rank_svd_r8", lowrank_forward, approx3, svd_bytes, x, cube, dense_ms, args.repeats))

            # Select the fastest lossless composite; all candidates retain full residual.
            best = min(candidates, key=lambda r: r["composite_ms"])
            row = {"block": bi+1, "distribution": kind, "matrix": mi+1, "candidates": candidates, "best": best["method"]}
            block_rows.append(row)
            results.append(row)
        print(json.dumps({"event":"block_complete","block":bi+1,"distribution":kind,
                          "matrices":len(block_rows),"best_methods":[r["best"] for r in block_rows]}), flush=True)
        del block

    flattened = [c for r in results for c in r["candidates"]]
    bests = [next(c for c in r["candidates"] if c["method"] == r["best"]) for r in results]
    summary = {
        "experiment": "small configurable FP16 matrix comparison; 3D polynomial vs 2D coordinate vs rank-8 SVD",
        "shape": [OUT, IN_Y, IN_W],
        "batch": args.batch,
        "repeats": args.repeats,
        "threads": args.threads,
        "synthetic_only": True,
        "residual_policy": "FP16 represented component plus FP16 residual; exact reconstruction checked elementwise; failed candidates fall back to original FP16 tile",
        "block_count": args.blocks,
        "matrices_per_block": args.matrices_per_block,
        "weight_dtype": "float16",
        "total_original_bytes": sum(c["original_bytes"] for c in bests),
        "best_composite_speedup_geomean": float(torch.tensor([c["speedup"] for c in bests]).log().mean().exp()),
        "best_storage_reduction_geomean": float(torch.tensor([c["storage_reduction"] for c in bests]).log().mean().exp()),
        "max_relative_output_error": max(c["relative_output_error"] for c in flattened),
        "exact_reconstruction_candidate_count": sum(c["exact_weight_reconstruction"] for c in flattened),
        "fallback_candidate_count": sum(c["fallback_to_original"] for c in flattened),
        "mean_best_composite_speedup": sum(c["speedup"] for c in bests)/len(bests),
        "mean_best_storage_reduction": sum(c["storage_reduction"] for c in bests)/len(bests),
        "best_method_counts": {m:sum(r["best"]==m for r in results) for m in ("3d_polynomial_d2","2d_coordinate_d4","low_rank_svd_r8")},
        "results": results,
    }
    Path(args.report).write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"event":"final_summary", **{k:v for k,v in summary.items() if k!="results"}, "report":args.report}), flush=True)


if __name__ == "__main__":
    main()
