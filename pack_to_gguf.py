#!/usr/bin/env python3
"""MORPH hybrid pack -> GGUF converter (llama.cpp bridge, disk-bounded).

Rebuilds a runnable GGUF where EVERY weight tensor is decoded from the
MORPH hybrid.pack (the pack is the single source of truth for weights).
A template GGUF (the same file the pack was encoded from) supplies all
metadata: architecture, hyperparameters, tokenizer, chat template.

No HF directory, no convert_hf_to_gguf.py, no intermediate files:

    hybrid.pack + template.gguf  ->  this tool  ->  out.gguf
                                     -> llama-cli / llama-completion

Output dtypes:
    --outtype f16    every tensor F16 (3.6 GB for this model)
    --outtype q8_0   every tensor Q8_0 (~2.0 GB)  [default: recommended]
    --outtype bf16   every tensor BF16

Usage:
    python3 pack_to_gguf.py <pack_dir> <template.gguf> <out.gguf> [--outtype q8_0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import gguf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codec_hybrid import (  # noqa: E402
    _record_lo_scale,
    decode_record_codes,
    dequant_uniform,
    iter_subrecords,
)

FTYPE = {"f16": gguf.LlamaFileType.MOSTLY_F16,
         "bf16": gguf.LlamaFileType.MOSTLY_BF16,
         "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0}


def decode_tensor_f32(rec, n_words: int) -> np.ndarray:
    """Full dequantized F32 tensor from one hybrid record (segment-aware)."""
    out = np.empty(n_words, dtype=np.float32)
    for a, b, sub in iter_subrecords(rec):
        codes, _ = decode_record_codes(sub)
        lo, sc = _record_lo_scale(sub)
        out[a:b] = dequant_uniform(codes, lo, sc)
        del codes
    return out


def copy_metadata(reader, writer, file_type):
    """Copy every KV field from the template (arch written by the writer)."""
    skipped = set()
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE \
                or field.name.startswith("GGUF."):
            continue
        if field.name == gguf.Keys.General.FILE_TYPE:
            writer.add_key_value(field.name, file_type, gguf.GGUFValueType.UINT32)
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        val = field.contents()
        if val is None:
            skipped.add(field.name)
            continue
        writer.add_key_value(field.name, val, val_type,
                             sub_type=sub_type if sub_type is not None else None)
    return skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack_dir")
    ap.add_argument("template")
    ap.add_argument("out")
    ap.add_argument("--outtype", default="q8_0", choices=list(FTYPE))
    args = ap.parse_args()

    t0 = time.time()
    index = json.load(open(os.path.join(args.pack_dir, "index.json")))
    pack_path = os.path.join(args.pack_dir, "hybrid.pack")
    pk = open(pack_path, "rb")

    reader = gguf.GGUFReader(args.template, "r")
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    print(f"template arch: {arch}, tensors: {len(reader.tensors)}, "
          f"pack tensors: {len(index)}")

    writer = gguf.GGUFWriter(args.out, arch)
    skipped = copy_metadata(reader, writer, FTYPE[args.outtype])
    if skipped:
        print(f"skipped {len(skipped)} empty fields: {sorted(skipped)[:5]} ...")

    qtype = gguf.GGMLQuantizationType.Q8_0 if args.outtype == "q8_0" else \
        (gguf.GGMLQuantizationType.F16 if args.outtype == "f16"
         else gguf.GGMLQuantizationType.BF16)

    n_out = 0
    out_bytes = 0
    for t in reader.tensors:                      # template order for locality
        if t.name not in index:
            raise RuntimeError(f"template tensor {t.name} missing from pack")
        e = index[t.name]
        # stream the record straight from the pack file
        pk.seek(e["offset"])
        rec = pk.read(e["bytes"])
        n_words = e["bf16_bytes"] // 2
        f32 = decode_tensor_f32(memoryview(rec), n_words)
        shape = tuple(int(x) for x in t.shape)
        arr = f32.reshape(shape)
        if qtype == gguf.GGMLQuantizationType.Q8_0:
            data = gguf.quantize(arr, qtype)
            writer.add_tensor(t.name, data, raw_dtype=qtype)
        elif qtype == gguf.GGMLQuantizationType.BF16:
            u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
            b = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1)))
                 & np.uint32(0xFFFF0000)) >> np.uint32(16)
            writer.add_tensor(t.name, b.astype(np.uint16), raw_dtype=qtype)
        else:
            writer.add_tensor(t.name, arr.astype(np.float16), raw_dtype=qtype)
        out_bytes += arr.size * (1 if qtype == gguf.GGMLQuantizationType.Q8_0 else 2)
        n_out += 1
        if n_out % 200 == 0:
            print(f"  [{n_out}/{len(index)}] {t.name[:52]:<52} "
                  f"elapsed {time.time()-t0:6.0f}s", flush=True)
        del rec, f32, arr

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()
    print(f"DONE: {n_out} tensors from pack -> {args.out} "
          f"({out_bytes/1e6:.1f} MB weights, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
