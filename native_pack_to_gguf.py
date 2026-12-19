#!/usr/bin/env python3
"""MORPH native pack -> exact GGUF rebuild (representation lossless).

Every tensor is written with its ORIGINAL GGML type, original ne dims and
byte-identical data decoded from native.pack. ALL KV metadata is copied
verbatim from the template (architecture, hyperparameters, tokenizer, chat
template, general.file_type — everything). Result: a GGUF structurally
identical to the original, with weights that came solely from the pack.

Usage:
    python3 native_pack_to_gguf.py <pack_dir> <template.gguf> <out.gguf>
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np
import gguf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codec_native import decode_tensor_native  # noqa: E402


def copy_metadata(reader, writer):
    """Copy EVERY KV field verbatim (file_type included). Writer re-emits
    only general.architecture and GGUF.* version fields."""
    copied, skipped = 0, []
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE \
                or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        val = field.contents()
        if val is None:
            skipped.append(field.name)
            continue
        writer.add_key_value(field.name, val, val_type,
                             sub_type=sub_type if sub_type is not None else None)
        copied += 1
    return copied, skipped


def frame_bytes(data: bytes, qtype, ne: list):
    """Frame raw block/typed bytes so the writer re-derives the exact ne."""
    ne_np = list(reversed(ne))                       # numpy order
    block, tsize = gguf.GGML_QUANT_SIZES[qtype]
    if block == 1:
        esz = tsize                                  # F16:2 F32:4
        bytes_last = ne_np[-1] * esz
        shape = tuple(ne_np[:-1]) + (bytes_last,)
    else:
        bytes_last = ne_np[-1] // block * tsize
        shape = tuple(ne_np[:-1]) + (bytes_last,)
    return np.frombuffer(data, dtype=np.uint8).reshape(shape)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("pack_dir")
    ap.add_argument("template")
    ap.add_argument("out")
    args = ap.parse_args()

    t0 = time.time()
    index = json.load(open(os.path.join(args.pack_dir, "index.json")))
    pk = open(os.path.join(args.pack_dir, "native.pack"), "rb")

    reader = gguf.GGUFReader(args.template, "r")
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    print(f"template arch: {arch}, tensors: {len(reader.tensors)}, "
          f"pack tensors: {len(index)}")

    writer = gguf.GGUFWriter(args.out, arch)
    copied, skipped = copy_metadata(reader, writer)
    print(f"metadata: {copied} fields copied"
          + (f", {len(skipped)} empty skipped" if skipped else ""))

    n_out = 0
    for t in reader.tensors:
        if t.name not in index:
            raise RuntimeError(f"template tensor {t.name} missing from pack")
        e = index[t.name]
        pk.seek(e["offset"])
        rec = pk.read(e["bytes"])
        qtype = gguf.GGMLQuantizationType(e["ggml_type"])
        dec, _ = decode_tensor_native(rec, 0, qtype)
        sha = hashlib.sha256(dec).hexdigest()
        assert sha == e["sha256"], f"{t.name}: pack decode hash mismatch"
        assert len(dec) == t.n_bytes, f"{t.name}: size mismatch"
        writer.add_tensor(t.name, frame_bytes(dec, qtype, e["ne"]),
                          raw_dtype=qtype)
        n_out += 1
        if n_out % 100 == 0:
            print(f"  [{n_out}/{len(index)}] elapsed {time.time()-t0:6.0f}s",
                  flush=True)
        del rec, dec

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()
    print(f"DONE: {n_out} tensors -> {args.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
