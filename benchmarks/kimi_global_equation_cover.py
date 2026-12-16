"""Whole-matrix sequential equation fitting on one real Kimi expert matrix.

No tiling. The existing greedy fitter repeatedly discovers an equation against
the current residual, subtracts it, and refits the selected equations jointly.
The target is <=5% relative Frobenius error and <=5% activation-output error.
The persisted payload excludes regenerable runtime lookup buffers.
"""
from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from kimi_real_weights import BUNDLE, LAYERS_AND_PROJECTIONS, REPO, decode_mxfp4
from morph import fit_equation_cover

ERROR_LIMIT = 0.05
MAX_EQUATIONS = 32
TARGET_EXPLAINED_ENERGY = 1.0 - ERROR_LIMIT**2
SEED = 20261216


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().contiguous().cpu().numpy().tobytes()


def encode_equation_payload(operator) -> bytes:
    """Minimal persistent state; runtime moment tables are regenerated on load."""
    chunks = [b"MORPHEQ1"]
    metadata = operator._equation_metadata
    chunks.append(struct.pack("<III", len(metadata), len(metadata[0][3]) if metadata else 0,
                              len(operator.weight_shape)))
    for modulus, support, residue, powers in metadata:
        chunks.append(struct.pack("<II", modulus, residue))
        chunks.append(struct.pack("<I", len(support)))
        chunks.append(struct.pack("<" + "i" * len(support), *support))
        chunks.append(struct.pack("<I", len(powers)))
        for power in powers:
            chunks.append(struct.pack("<" + "B" * len(power), *power))
    chunks.append(tensor_bytes(operator.coefficient_values))
    if operator.residual_dense.numel():
        chunks.append(b"D")
        chunks.append(tensor_bytes(operator.residual_dense))
    else:
        chunks.append(b"S")
        chunks.append(tensor_bytes(operator.residual_out))
        chunks.append(tensor_bytes(operator.residual_in))
        chunks.append(tensor_bytes(operator.residual_values))
    return b"".join(chunks)


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).norm() /
                 expected.float().norm().clamp_min(1e-12))


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    path = hf_hub_download(repo_id=REPO, filename=BUNDLE, repo_type="model")
    layer, projection = LAYERS_AND_PROJECTIONS[0]
    prefix = (f"language_model.model.layers.{layer}.block_sparse_moe."
              f"experts.0.{projection}")
    with safe_open(path, framework="pt", device="cpu") as f:
        packed = f.get_tensor(prefix + ".weight_packed").contiguous()
        scales = f.get_tensor(prefix + ".weight_scale").contiguous()
        weight = decode_mxfp4(packed, scales).contiguous()

    if tuple(weight.shape) != (3072, 3584):
        raise RuntimeError(f"Expected full 3072x3584 matrix, got {tuple(weight.shape)}")

    print(json.dumps({
        "stage": "loaded_full_matrix",
        "shape": list(weight.shape),
        "matrix_values": weight.numel(),
        "max_equations": MAX_EQUATIONS,
        "target_relative_error": ERROR_LIMIT,
        "target_explained_energy": TARGET_EXPLAINED_ENERGY,
        "tiling": False,
    }), flush=True)

    checkpoints = []

    def on_progress(metrics, residual, equations):
        item = dict(metrics)
        checkpoints.append(item)
        print(json.dumps({"stage": "equation_selected", **item}), flush=True)

    operator, report = fit_equation_cover(
        weight,
        degree=1,
        moduli=(2, 3),
        max_equations=MAX_EQUATIONS,
        target_residual_fraction=0.0,
        target_explained_energy=TARGET_EXPLAINED_ENERGY,
        min_candidate_r2=0.0005,
        progress_callback=on_progress,
    )

    reconstructed = operator.dense_weight()
    weight_error = relative_error(reconstructed, weight)
    torch.manual_seed(SEED + 1)
    x = torch.randn(512, weight.shape[1], dtype=torch.float32)
    reference = F.linear(x, weight.float())
    actual = operator(x)
    output_error = relative_error(actual, reference)

    payload = encode_equation_payload(operator)
    native_payload = tensor_bytes(packed) + tensor_bytes(scales)
    payload_z = zlib.compress(payload, level=9)
    native_z = zlib.compress(native_payload, level=9)
    meets_error = weight_error <= ERROR_LIMIT and output_error <= ERROR_LIMIT

    result = {
        "dataset": REPO,
        "bundle": BUNDLE,
        "matrix": {"layer": layer, "projection": projection, "shape": list(weight.shape)},
        "tiling": False,
        "algorithm": "greedy sequential equation discovery on full-matrix residual; joint coefficient refit",
        "search": {
            "degree": 1,
            "moduli": [2, 3],
            "max_equations": MAX_EQUATIONS,
            "target_explained_energy": TARGET_EXPLAINED_ENERGY,
            "candidate_count": report.candidate_count,
            "equations_selected": report.equation_count,
            "equation_coefficients": report.equation_parameters,
            "fit_seconds": report.fit_seconds,
            "checkpoints": checkpoints,
        },
        "errors": {
            "relative_weight_frobenius": weight_error,
            "relative_activation_output": output_error,
            "limit": ERROR_LIMIT,
            "both_within_limit": meets_error,
        },
        "storage": {
            "native_mxfp4_raw_bytes": len(native_payload),
            "native_mxfp4_zlib_bytes": len(native_z),
            "morph_persistent_raw_bytes": len(payload),
            "morph_persistent_zlib_bytes": len(payload_z),
            "ratio_vs_native_raw": len(native_payload) / max(len(payload), 1),
            "ratio_vs_native_zlib": len(native_z) / max(len(payload_z), 1),
            "equation_runtime_cache_excluded": True,
            "residual_values": report.residual_values,
            "residual_fraction": report.residual_fraction,
            "residual_is_dense": bool(operator.residual_dense.numel()),
        },
        "pass": meets_error,
    }
    Path("kimi_global_equation_results.json").write_text(json.dumps(result, indent=2))
    lines = [
        "# MORPH — whole-matrix sequential equation fit",
        "",
        f"Matrix: layer {layer}, {projection}, {weight.shape[0]}×{weight.shape[1]}. No tiling.",
        f"Equations: {report.equation_count}/{MAX_EQUATIONS}.",
        f"Relative weight error: {weight_error:.4%}.",
        f"Relative activation-output error: {output_error:.4%}.",
        f"Raw storage ratio vs native MXFP4: {result['storage']['ratio_vs_native_raw']:.4f}×.",
        f"Zlib storage ratio vs equally compressed native MXFP4: {result['storage']['ratio_vs_native_zlib']:.4f}×.",
        f"Pass (both errors <=5%): {meets_error}.",
        "",
        "Runtime lookup buffers are regenerated and excluded from persistent storage; equation coefficients, metadata, and residual are included.",
    ]
    Path("kimi_global_equation_results.md").write_text("\n".join(lines))
    print(json.dumps({"stage": "complete", **result}, flush=True))
    if not meets_error:
        raise SystemExit("The whole-matrix representation failed the 5% error requirement.")


if __name__ == "__main__":
    main()
