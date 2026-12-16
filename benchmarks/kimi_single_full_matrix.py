"""Treat one complete Kimi expert matrix as a single MORPH tile.

The tested source is the first real Kimi K3.1 expert-0 matrix (layer 1 w1),
shape 3072x3584. No subdivision is performed. Equation bases are fitted to
the whole matrix; residuals are then quantized and selected by measured
weight and synthetic-activation output error.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from kimi_real_weights import BUNDLE, REPO, decode_mxfp4, LAYERS_AND_PROJECTIONS
from kimi_tile_mixed_search import quantize_e2m1_residual, quantize_residual

ERROR_LIMIT = 0.05
BATCH = 64
SEED = 20261216
POWER_ITERATIONS = 2
RANKS = (2, 4, 8)
DEGREES = (1, 2, 3, 4)


def poly_basis(length: int, degree: int) -> torch.Tensor:
    x = torch.linspace(-1.0, 1.0, length, dtype=torch.float32)
    return torch.stack([x.pow(i) for i in range(degree + 1)], dim=1)


def fit_surface(weight: torch.Tensor, degree: int):
    m, n = weight.shape
    br, bc = poly_basis(m, degree), poly_basis(n, degree)
    pr, pc = torch.linalg.pinv(br), torch.linalg.pinv(bc)
    coeff = (pr @ weight @ pc.T).to(torch.float16)
    estimate = br @ coeff.float() @ bc.T
    return estimate, coeff.numel() * 2


def randomized_svd(weight: torch.Tensor, rank: int):
    m, n = weight.shape
    width = min(rank + 8, min(m, n))
    omega = torch.randn(n, width, dtype=weight.dtype)
    y = weight @ omega
    q, _ = torch.linalg.qr(y, mode="reduced")
    for _ in range(POWER_ITERATIONS):
        z, _ = torch.linalg.qr(weight.T @ q, mode="reduced")
        q, _ = torch.linalg.qr(weight @ z, mode="reduced")
    small = q.T @ weight
    u_small, singular, vh = torch.linalg.svd(small, full_matrices=False)
    u = q @ u_small[:, :rank]
    return u.contiguous(), singular[:rank].contiguous(), vh[:rank].contiguous()


def fit_polynomial_svd(weight: torch.Tensor, rank: int, degree: int, factors):
    u, singular, vh = factors
    m, n = weight.shape
    br, bc = poly_basis(m, degree), poly_basis(n, degree)
    pr, pc = torch.linalg.pinv(br), torch.linalg.pinv(bc)
    left_coeffs, right_coeffs = [], []
    for k in range(rank):
        root = singular[k].clamp_min(0).sqrt()
        left_coeffs.append(pr @ (u[:, k] * root))
        right_coeffs.append(pc @ (vh[k, :] * root))
    left_coeffs = torch.stack(left_coeffs, dim=1).to(torch.float16)
    right_coeffs = torch.stack(right_coeffs, dim=1).to(torch.float16)
    left = br @ left_coeffs.float()
    right = bc @ right_coeffs.float()
    estimate = left @ right.T
    stored = (left_coeffs.numel() + right_coeffs.numel()) * 2
    return estimate, stored


def output_error(x, original, reconstructed):
    ref = F.linear(x, original)
    got = F.linear(x, reconstructed)
    return float((got - ref).norm() / ref.norm().clamp_min(1e-12))


def candidates(weight):
    m, n = weight.shape
    out = [("zero_base", torch.zeros_like(weight), 0)]
    for degree in DEGREES:
        estimate, size = fit_surface(weight, degree)
        out.append((f"coordinate_surface_degree_{degree}", estimate, size))
    row = weight.mean(dim=1)
    col = weight.mean(dim=0)
    mean = weight.mean()
    additive = (row - mean)[:, None] + (col - mean)[None, :] + mean
    out.append(("row_column_additive", additive, (m + n + 1) * 2))
    for rank in RANKS:
        factors = randomized_svd(weight, rank)
        for degree in DEGREES:
            estimate, size = fit_polynomial_svd(weight, rank, degree, factors)
            out.append((f"randomized_svd{rank}_polynomial_factors_degree_{degree}", estimate, size))
    return out


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    repo_path = hf_hub_download(repo_id=REPO, filename=BUNDLE, repo_type="model")
    layer, projection = LAYERS_AND_PROJECTIONS[0]
    prefix = f"language_model.model.layers.{layer}.block_sparse_moe.experts.0.{projection}"
    with safe_open(repo_path, framework="pt", device="cpu") as f:
        weight = decode_mxfp4(f.get_tensor(prefix + ".weight_packed"),
                              f.get_tensor(prefix + ".weight_scale")).float().contiguous()
    m, n = weight.shape
    if (m, n) != (3072, 3584):
        raise RuntimeError(f"Expected full Kimi matrix 3072x3584, got {m}x{n}")
    native_bytes = weight.numel() // 2 + weight.numel() // 32
    x = torch.randn(BATCH, n)
    norm = float(weight.norm().clamp_min(1e-12))
    results = []
    for name, base, base_bytes in candidates(weight):
        residual = weight - base
        residual_options = [
            ("e2m1_4bit", *quantize_e2m1_residual(residual)),
            ("signed_1bit_e8m0", *quantize_residual(residual, 1, "e8m0")),
            ("signed_2bit_e8m0", *quantize_residual(residual, 2, "e8m0")),
            ("signed_3bit_e8m0", *quantize_residual(residual, 3, "e8m0")),
        ]
        for qname, residual_hat, residual_bytes, layout in residual_options:
            reconstructed = base + residual_hat
            werr = float((reconstructed - weight).norm()) / norm
            aerr = output_error(x, weight, reconstructed)
            results.append({
                "method": name,
                "residual_quantizer": qname,
                "base_bytes": base_bytes,
                "residual_bytes": residual_bytes,
                "encoded_bytes": 24 + base_bytes + residual_bytes,
                "native_mxfp4_bytes": native_bytes,
                "ratio_vs_native_mxfp4": native_bytes / (24 + base_bytes + residual_bytes),
                "relative_weight_error": werr,
                "relative_activation_output_error": aerr,
                "meets_95pct_accuracy": werr <= ERROR_LIMIT and aerr <= ERROR_LIMIT,
                "residual_layout": layout,
            })
        del residual, residual_options
    results.append({
        "method": "native_mxfp4_passthrough",
        "residual_quantizer": "native_mxfp4",
        "base_bytes": 0,
        "residual_bytes": native_bytes,
        "encoded_bytes": native_bytes,
        "native_mxfp4_bytes": native_bytes,
        "ratio_vs_native_mxfp4": 1.0,
        "relative_weight_error": 0.0,
        "relative_activation_output_error": 0.0,
        "meets_95pct_accuracy": True,
    })
    valid = [r for r in results if r["meets_95pct_accuracy"]]
    selected = min(valid, key=lambda r: (r["encoded_bytes"], r["relative_activation_output_error"]))
    result = {
        "dataset": REPO,
        "bundle": BUNDLE,
        "matrix": {"layer": layer, "projection": projection, "shape": [m, n]},
        "tile_shape": [m, n],
        "tile_count": 1,
        "no_subdivision": True,
        "activation_test": f"{BATCH} seeded Gaussian vectors; synthetic, not model-captured",
        "error_limit": ERROR_LIMIT,
        "native_mxfp4_bytes": native_bytes,
        "selected": selected,
        "all_candidates": results,
    }
    Path("kimi_single_full_matrix_results.json").write_text(json.dumps(result, indent=2))
    lines = [
        "# MORPH — one complete Kimi matrix as one tile", "",
        f"Matrix: layer {layer}, {projection}, {m}×{n}. No subdivision.", "",
        "| Metric | Selected result |",
        "|---|---:|",
        f"| Weight error | {selected['relative_weight_error']:.4%} |",
        f"| Activation-output error | {selected['relative_activation_output_error']:.4%} |",
        f"| Encoded bytes | {selected['encoded_bytes']:,} |",
        f"| Native MXFP4 bytes | {native_bytes:,} |",
        f"| Storage ratio vs native MXFP4 | {selected['ratio_vs_native_mxfp4']:.4f}× |",
        f"| Equation | {selected['method']} |",
        f"| Residual | {selected['residual_quantizer']} |",
        f"| Candidates meeting 5% | {len(valid)}/{len(results)} |",
        "", "## Best candidates", "",
        "| Equation | Residual | Bytes | Weight error | Output error | Ratio |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in sorted(valid, key=lambda x: x["encoded_bytes"])[:15]:
        lines.append(
            f"| {r['method']} | {r['residual_quantizer']} | {r['encoded_bytes']:,} | "
            f"{r['relative_weight_error']:.3%} | {r['relative_activation_output_error']:.3%} | "
            f"{r['ratio_vs_native_mxfp4']:.3f}× |"
        )
    Path("kimi_single_full_matrix_results.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"shape": [m, n], "selected": selected, "valid_candidates": len(valid)}, flush=True))


if __name__ == "__main__":
    main()
