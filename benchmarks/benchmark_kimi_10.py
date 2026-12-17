#!/usr/bin/env python3
"""Run MORPH against selected real Kimi K3.1 Pro MXFP4 expert matrices.

Default selection: layer 1, w1, routed expert 0 from the public
AlephFunk/Kimi-K3.1-Pro-expert-slices-0-15 repository.

Downloads and processes one expert bundle at a time. It never dequantizes
MXFP4 to FP16. Use --expert-ids to select one or more expert IDs explicitly.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morph_rules import decode_bundle, encode_bundle, encode_expert, pack_codes


REPO_ID = "AlephFunk/Kimi-K3.1-Pro-expert-slices-0-15"
ROWS, COLS = 3072, 3584


def load_one(repo_id: str, expert_id: int, layer: int, projection: str,
             keep_cache: bool) -> tuple[str, bytes, bytes, str, tuple[int, ...], tuple[int, ...], str]:
    try:
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
    except ImportError as exc:
        raise SystemExit(
            "Missing optional dependencies. Install with: "
            "python -m pip install huggingface_hub safetensors numpy"
        ) from exc

    filename = f"bundles/expert-{expert_id:02d}.safetensors"
    path = Path(hf_hub_download(repo_id=repo_id, filename=filename))
    try:
        stem = f"layers.{layer}.block_sparse_moe.experts.{expert_id}.{projection}."
        with safe_open(str(path), framework="np") as sf:
            keys = set(sf.keys())
            matching = sorted(k for k in keys if stem in k)
            weight_candidates = [k for k in matching if k.endswith((".weight_packed", ".weight"))]
            scale_candidates = [k for k in matching if k.endswith((".weight_scale", ".scales"))]
            if len(weight_candidates) != 1:
                raise KeyError(f"expected one packed weight tensor for {stem!r}; found {weight_candidates}")
            if len(scale_candidates) != 1:
                raise KeyError(f"expected one scale tensor for {stem!r}; found {scale_candidates}")
            weight_key, scale_key = weight_candidates[0], scale_candidates[0]
            weight = sf.get_tensor(weight_key)
            scales = sf.get_tensor(scale_key)
            weight_shape = tuple(int(x) for x in weight.shape)
            scale_shape = tuple(int(x) for x in scales.shape)
            scale_dtype = str(scales.dtype)
            if str(weight.dtype) != "uint8":
                raise TypeError(f"expected packed uint8 weight bytes, got {weight.dtype}")
            if scale_dtype != "uint8":
                raise TypeError(f"expected raw uint8 E8M0 scales, got {scale_dtype}")
            packed = weight.tobytes(order="C")
            scale_bytes = scales.tobytes(order="C")
        if len(packed) * 2 != ROWS * COLS:
            raise ValueError(
                f"unexpected packed weight size {len(packed)} bytes / shape {weight_shape}; "
                f"expected {ROWS * COLS // 2} bytes for {ROWS}x{COLS} nibbles"
            )
        return (f"layer{layer}_expert{expert_id}_{projection}", packed, scale_bytes,
                weight_key, weight_shape, scale_shape, scale_dtype)
    finally:
        if not keep_cache:
            # Keep the Hugging Face cache intact: snapshot blobs may be shared.
            pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=REPO_ID)
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--projection", choices=("w1", "w2", "w3"), default="w1")
    parser.add_argument("--expert-ids", default="0")
    parser.add_argument("--keep-cache", action="store_true")
    parser.add_argument("--output", default="kimi_morph_one_expert.morph")
    parser.add_argument("--report", default="kimi_morph_one_expert_report.json")
    args = parser.parse_args()
    expert_ids = [int(x.strip()) for x in args.expert_ids.split(",") if x.strip()]
    if not expert_ids or len(set(expert_ids)) != len(expert_ids):
        parser.error("provide one or more distinct expert IDs")
    if any(x < 0 or x > 15 for x in expert_ids):
        parser.error("expert IDs must be in the repository's 0..15 range")
    if args.layer < 1 or args.layer > 92:
        parser.error("Kimi routed MoE layers are indexed 1..92")

    records = {}
    originals = {}
    metadata = []
    baseline_bytes = 0
    started = time.perf_counter()
    for expert_id in expert_ids:
        name, packed, scales, tensor_key, packed_shape, scale_shape, scale_dtype = load_one(
            args.repo, expert_id, args.layer, args.projection, args.keep_cache
        )
        codes = bytearray(len(packed) * 2)
        for i, byte in enumerate(packed):
            codes[2 * i] = byte & 0x0f
            codes[2 * i + 1] = byte >> 4
        codes = bytes(codes)
        if pack_codes(codes) != packed:
            raise RuntimeError(f"nibble round-trip failed for {tensor_key}")
        records[name] = encode_expert(codes, ROWS, COLS, scales)
        originals[name] = (codes, scales)
        baseline_bytes += len(packed) + len(scales)
        metadata.append({
            "expert_id": expert_id,
            "tensor_key": tensor_key,
            "logical_shape": [ROWS, COLS],
            "packed_tensor_shape": list(packed_shape),
            "packed_weight_bytes": len(packed),
            "scale_bytes": len(scales),
            "scale_tensor_shape": list(scale_shape),
            "scale_dtype": scale_dtype,
        })
        del packed, scales, codes
        gc.collect()

    bundle = encode_bundle(records)
    decoded = decode_bundle(bundle)
    for name, expected in originals.items():
        if decoded[name] != expected:
            raise RuntimeError(f"exact code/scale reconstruction failed: {name}")
    output = Path(args.output)
    output.write_bytes(bundle)
    elapsed = time.perf_counter() - started
    report = {
        "source_repo": args.repo,
        "layer": args.layer,
        "projection": args.projection,
        "expert_ids": expert_ids,
        "shape": [ROWS, COLS],
        "baseline_native_mxfp4_plus_scales_bytes": baseline_bytes,
        "morph_bundle_bytes_including_metadata": len(bundle),
        "ratio_morph_over_baseline": len(bundle) / baseline_bytes,
        "savings_percent": (1 - len(bundle) / baseline_bytes) * 100,
        "exact_round_trip_codes_and_scales": True,
        "elapsed_seconds": round(elapsed, 3),
        "output": str(output.resolve()),
        "matrices": metadata,
    }
    report_path = Path(args.report)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
