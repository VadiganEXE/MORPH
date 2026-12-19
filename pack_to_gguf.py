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
    """Full dequantized F32 tensor from one hybrid record (segment-aware).

    Only for SMALL tensors — big ones must use iter_segments_f32 so the
    full-tensor f32 array (2 GB for token_embd) never exists at once.
    """
    out = np.empty(n_words, dtype=np.float32)
    for a, b, sub in iter_subrecords(rec):
        codes, _ = decode_record_codes(sub)
        lo, sc = _record_lo_scale(sub)
        out[a:b] = dequant_uniform(codes, lo, sc)
        del codes
    return out


def iter_segments_f32(rec, n_words: int):
    """Yield (a, b, f32_chunk) per hybrid segment — bounded RAM."""
    for a, b, sub in iter_subrecords(rec):
        codes, _ = decode_record_codes(sub)
        lo, sc = _record_lo_scale(sub)
        yield a, b, dequant_uniform(codes, lo, sc)
        del codes


BIG_WORDS = 8_000_000                   # tensors above this stream per segment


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

    # use_temp_file spills everything past 256 MB to /tmp, doubling peak
    # disk (out + spool); with enough free RAM, keeping tensors in memory
    # halves the disk cost. Override with MORPH_WRITER_TEMP=1.
    use_temp = os.environ.get("MORPH_WRITER_TEMP", "0") == "1"
    writer = gguf.GGUFWriter(args.out, arch, use_temp_file=use_temp)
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
        # ReaderTensor.shape is RAW ne order — the numpy layout is reversed;
        # passing it unreversed would write a TRANSPOSED tensor into the file
        shape = tuple(int(x) for x in reversed(t.shape))
        ndim = len(shape)
        row = shape[-1] if shape else n_words        # contiguous dim (ne[0])
        # dtype plan, mirroring how llama.cpp itself picks types:
        #   1-D tensors keep the template's exact dtype (norms / ssm_a /
        #   conv1d — the loader expects e.g. ssm_conv1d unquantized);
        #   2-D+ matrices get the requested outtype, falling back to F16
        #   when the contiguous row is not 32-aligned (Q8_0 block size)
        if ndim <= 1:
            qtype_eff = t.tensor_type
        elif qtype == gguf.GGMLQuantizationType.Q8_0 and row % 32:
            # unquantizable rows: keep the template dtype when it is already
            # unquantized (e.g. ssm_conv1d must stay F32 for the loader),
            # otherwise F16
            qtype_eff = t.tensor_type \
                if t.tensor_type in (gguf.GGMLQuantizationType.F32,
                                     gguf.GGMLQuantizationType.F16,
                                     gguf.GGMLQuantizationType.BF16) \
                else gguf.GGMLQuantizationType.F16
        else:
            qtype_eff = qtype
        big = n_words > BIG_WORDS
        if not big:
            f32 = decode_tensor_f32(memoryview(rec), n_words)
            arr = f32.reshape(shape)
            if qtype_eff == gguf.GGMLQuantizationType.Q8_0:
                data = gguf.quantize(arr, qtype)
                writer.add_tensor(t.name, data, raw_dtype=qtype)
            elif qtype_eff == gguf.GGMLQuantizationType.BF16:
                from gguf_store import f32_to_bf16_bytes
                b = np.frombuffer(f32_to_bf16_bytes(arr),
                                  dtype=np.uint16).reshape(shape)
                writer.add_tensor(t.name, b, raw_dtype=qtype_eff)
            elif qtype_eff == gguf.GGMLQuantizationType.F32:
                writer.add_tensor(t.name, arr, raw_dtype=qtype_eff)
            else:
                writer.add_tensor(t.name, arr.astype(np.float16),
                                  raw_dtype=qtype_eff)
            out_bytes += int(arr.size * 34 / 32) \
                if qtype_eff == gguf.GGMLQuantizationType.Q8_0 else arr.size * 4 \
                if qtype_eff == gguf.GGMLQuantizationType.F32 else arr.size * 2
            del f32, arr
        else:
            # BIG tensor: decode + convert per hybrid segment; the result is
            # assembled as final on-disk bytes so the f32 never fully exists
            # (token_embd: 508M words -> 2 GB f32 if decoded at once)
            from gguf_store import f32_to_bf16_bytes
            assert n_words % row == 0, "segment/row misalignment"
            buf = bytearray()
            for a, b, f32c in iter_segments_f32(memoryview(rec), n_words):
                arrc = f32c.reshape(-1, row)
                if qtype_eff == gguf.GGMLQuantizationType.Q8_0:
                    buf += gguf.quantize(arrc, qtype_eff).tobytes()
                elif qtype_eff == gguf.GGMLQuantizationType.BF16:
                    buf += f32_to_bf16_bytes(arrc)
                elif qtype_eff == gguf.GGMLQuantizationType.F32:
                    buf += arrc.tobytes()
                else:
                    buf += arrc.astype(np.float16).tobytes()
                del arrc, f32c
            flat = np.frombuffer(buf, dtype=np.uint8)   # no copy
            # PRESERVE the tensor's ndim in the byte framing so the writer
            # re-derives the exact template ne list (a 2D collapse of the
            # 3D ffn_*_exps tensors would transpose-corrupt the experts)
            if qtype_eff == gguf.GGMLQuantizationType.Q8_0:
                byte_shape = shape[:-1] + (row // 32 * 34,)
                writer.add_tensor(t.name, flat.reshape(byte_shape),
                                  raw_dtype=qtype_eff)
            elif qtype_eff == gguf.GGMLQuantizationType.BF16:
                writer.add_tensor(t.name,
                                  flat.view(np.uint16).reshape(shape),
                                  raw_dtype=qtype_eff)
            elif qtype_eff == gguf.GGMLQuantizationType.F32:
                writer.add_tensor(t.name,
                                  flat.view(np.float32).reshape(shape),
                                  raw_dtype=qtype_eff)
            else:
                writer.add_tensor(t.name,
                                  flat.view(np.float16).reshape(shape),
                                  raw_dtype=qtype_eff)
            out_bytes += len(buf)
            del buf, flat
        n_out += 1
        if n_out % 100 == 0 or big:
            print(f"  [{n_out}/{len(index)}] {t.name[:52]:<52} "
                  f"{'BIG' if big else '   '} elapsed {time.time()-t0:6.0f}s",
                  flush=True)
        del rec

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()
    print(f"DONE: {n_out} tensors from pack -> {args.out} "
          f"({out_bytes/1e6:.1f} MB weights, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
