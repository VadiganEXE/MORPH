#!/usr/bin/env python3
"""Streaming native rebuild WITHOUT the template GGUF:

  - weights: decoded from native.pack (byte-exact, sha256-asserted)
  - metadata + tensor inventory: from gguf_manifest.py output (captured from
    the ORIGINAL file at encode time — every KV field with type+contents,
    every tensor's name/GGML type/ne)

Bounded RAM (one tensor decoded at a time), zero spool, one output file.
Usage:
    python3 native_rebuild_from_manifest.py <pack_dir> <manifest.json> <out.gguf>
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


def field_value(spec):
    """Rebuild the value for writer.add_key_value from the manifest spec."""
    c = spec["contents"]
    if c["kind"] == "ndarray":
        return np.array(c["data"], dtype=c["dtype"])
    return c["value"]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("pack_dir")
    ap.add_argument("manifest")
    ap.add_argument("out")
    args = ap.parse_args()

    t0 = time.time()
    index = json.load(open(os.path.join(args.pack_dir, "index.json")))
    man = json.load(open(args.manifest))
    pk = open(os.path.join(args.pack_dir, "native.pack"), "rb")

    arch_field = man["fields"][gguf.Keys.General.ARCHITECTURE]
    arch = field_value(arch_field)
    print(f"arch (from manifest): {arch}, tensors: {len(index)}")

    writer = gguf.GGUFWriter(args.out, arch)
    n_fields = 0
    for name, spec in man["fields"].items():
        if name == gguf.Keys.General.ARCHITECTURE or name.startswith("GGUF."):
            continue
        types = spec["types"]
        vtype = gguf.GGUFValueType(types[0])
        sub_type = gguf.GGUFValueType(types[-1]) \
            if vtype == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(name, field_value(spec), vtype,
                             sub_type=sub_type if sub_type is not None else None)
        n_fields += 1
    print(f"metadata: {n_fields} fields from manifest")

    # tensor-info pass (order = manifest insertion order = original file order)
    for name, spec in man["tensors"].items():
        e = index[name]
        qtype = gguf.GGMLQuantizationType(spec["ggml_type"])
        ne_np = list(reversed(spec["ne"]))
        block, tsize = gguf.GGML_QUANT_SIZES[qtype]
        if block == 1:
            bytes_last = ne_np[-1] * tsize
        else:
            bytes_last = ne_np[-1] // block * tsize
        shape = tuple(ne_np[:-1]) + (bytes_last,)
        writer.add_tensor_info(name, shape, np.dtype(np.uint8),
                               spec["n_bytes"], raw_dtype=qtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    align = writer.data_alignment
    fout = writer.fout[0]
    pos = fout.tell()
    print(f"header+KV+TI: {pos:,} B, data alignment {align}")

    for i, (name, spec) in enumerate(man["tensors"].items()):
        e = index[name]
        assert e["sha256"] == spec["sha256"], f"{name}: pack/original sha mismatch"
        pk.seek(e["offset"])
        rec = pk.read(e["bytes"])
        qtype = gguf.GGMLQuantizationType(spec["ggml_type"])
        dec, _ = decode_tensor_native(rec, 0, qtype)
        h = hashlib.sha256(dec).hexdigest()
        assert h == spec["sha256"], f"{name}: decode != original sha"
        assert len(dec) == spec["n_bytes"], f"{name}: size mismatch"
        pad = (-pos) % align
        if pad:
            fout.write(b"\x00" * pad)
            pos += pad
        fout.write(dec)
        pos += len(dec)
        if (i + 1) % 80 == 0 or i == len(man["tensors"]) - 1:
            print(f"  [{i+1}/{len(index)}] pos={pos:,} "
                  f"elapsed {time.time()-t0:6.0f}s", flush=True)
        del rec, dec

    fout.close()
    print(f"DONE: {len(index)} tensors -> {args.out} "
          f"({os.path.getsize(args.out):,} B, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
