#!/usr/bin/env python3
"""MORPH -> Hugging Face export (fork delta, phase 1).

Regenerates a complete HF-format model directory purely from a MORPH
lossless.pack (plus the small config/tokenizer files) — the original
safetensors checkpoint is NOT needed. The output directory feeds the
STOCK llama.cpp converter:

    python3 convert_hf_to_gguf.py <export_dir> --out-file model.gguf

so the MORPH pack becomes the single source of truth:
  checkpoint --(morph encode)--> lossless.pack --(this tool)--> HF dir
  --(stock converter)--> GGUF --(stock llama-cli)--> inference

Pure Python + numpy + zstandard: no torch, no safetensors dependency
(safetensors format is written directly: 8-byte LE header length + JSON
header + raw BF16 payloads).

Usage:
  python3 morph_to_safetensors.py <pack_dir> <model_dir_small_files> <out_dir> [--max-bytes N]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys

sys.path.insert(0, "/home/z/my-project/morph")
import numpy as np  # noqa: E402
import codec_lossless as cl  # noqa: E402

SMALL_FILES = [
    "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json",
]


def write_safetensors(path: str, entries: dict):
    """entries: name -> (dtype, shape, raw_bytes). Writes BF16 payloads."""
    header = {}
    offset = 0
    blobs = []
    for name, (dtype, shape, data) in entries.items():
        end = offset + len(data)
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [offset, end]}
        blobs.append(data)
        offset = end
    hjson = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for b in blobs:
            f.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack_dir")
    ap.add_argument("model_dir", help="dir with config/tokenizer small files")
    ap.add_argument("out_dir")
    ap.add_argument("--max-bytes", type=int, default=1 << 62,
                    help="stop the export once this many total BF16 bytes would be exceeded")
    ap.add_argument("--max-tensor-bytes", type=int, default=1 << 62,
                    help="skip individual tensors larger than this (partial export for testing)")
    args = ap.parse_args()

    # pack-only handle: skip checkpoint mmap, load just index + pack mmap
    pack = cl.LosslessPack.__new__(cl.LosslessPack)
    pack.out_dir = args.pack_dir
    pack.pack_path = os.path.join(args.pack_dir, "lossless.pack")
    pack.index_path = os.path.join(args.pack_dir, "index.json")
    pack.store = None
    pack.load_index()

    os.makedirs(args.out_dir, exist_ok=True)
    for fn in SMALL_FILES:
        src = os.path.join(args.model_dir, fn)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(args.out_dir, fn))

    entries = {}
    total = 0
    for key in sorted(pack.index):
        e = pack.index[key]
        if e["bf16_bytes"] > args.max_tensor_bytes:
            print(f"[skip] {key} ({e['bf16_bytes']:,} B > --max-tensor-bytes)")
            continue
        if total + e["bf16_bytes"] > args.max_bytes:
            print(f"[limit reached] stopping before {key} ({e['bf16_bytes']:,} B)")
            break
        out = bytearray()
        for _, block in cl.iter_decoded_blocks(pack.record(key)):
            out += block          # bounded RAM: blocks are <=128 MB
        entries[key] = ("BF16", e["shape"], bytes(out))
        total += e["bf16_bytes"]
        del out

    out_path = os.path.join(args.out_dir, "model.safetensors")
    write_safetensors(out_path, entries)
    print(f"exported {len(entries)} tensors, {total:,} BF16 bytes -> {out_path}")
    with open(os.path.join(args.out_dir, "export_manifest.json"), "w") as f:
        json.dump({"n_tensors": len(entries), "bf16_bytes": total,
                   "families": sorted({cl.family_of(k) for k in entries})},
                  f, indent=1)


if __name__ == "__main__":
    main()
