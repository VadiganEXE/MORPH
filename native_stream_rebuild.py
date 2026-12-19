#!/usr/bin/env python3
"""Streaming native rebuild: pack -> GGUF writing ONE tensor at a time.

For big models the stock GGUFWriter either holds every tensor in RAM
(use_temp_file=False) or doubles disk via a spool copy (use_temp_file=True).
Neither fits a 4 GB / 10 GB host for a 3.8 GB model. This writer uses the
stock GGUFWriter to serialize header + KV + tensor-info (small), then
appends each tensor's decoded bytes directly to the file — bounded RAM,
zero spool.

The tensor-info offsets are computed by the stock writer as
ggml_pad(nbytes, data_alignment) per tensor, in add order — replicated here
by padding the file to data_alignment before each tensor write.

Usage:
    python3 native_stream_rebuild.py <pack_dir> <template.gguf> <out.gguf>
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
from codec_native import decode_tensor_native          # noqa: E402
from native_pack_to_gguf import copy_metadata, frame_bytes  # noqa: E402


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

    # pass 1: tensor-info table only (no data)
    for t in reader.tensors:
        e = index[t.name]
        ne = e["ne"]
        qtype = gguf.GGMLQuantizationType(e["ggml_type"])
        # frame_bytes needs the data to derive shape; for TI we only need
        # the shape — replicate frame_bytes' shape math without data
        ne_np = list(reversed(ne))
        block, tsize = gguf.GGML_QUANT_SIZES[qtype]
        if block == 1:
            bytes_last = ne_np[-1] * tsize
        else:
            bytes_last = ne_np[-1] // block * tsize
        shape = tuple(ne_np[:-1]) + (bytes_last,)
        # dtype: uint8 for all raw_dtype paths
        writer.add_tensor_info(t.name, shape, np.dtype(np.uint8),
                                int(t.n_bytes), raw_dtype=qtype)

    # serialize header + KV + TI into the real file
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    align = writer.data_alignment
    fout = writer.fout[0]
    pos = fout.tell()
    print(f"header+KV+TI: {pos:,} B, data alignment {align}")

    # pass 2: stream tensor data straight into the file
    for i, t in enumerate(reader.tensors):
        e = index[t.name]
        pk.seek(e["offset"])
        rec = pk.read(e["bytes"])
        qtype = gguf.GGMLQuantizationType(e["ggml_type"])
        dec, _ = decode_tensor_native(rec, 0, qtype)
        assert hashlib.sha256(dec).hexdigest() == e["sha256"], \
            f"{t.name}: pack decode hash mismatch"
        assert len(dec) == t.n_bytes, f"{t.name}: size mismatch"
        pad = (-pos) % align
        if pad:
            fout.write(b"\x00" * pad)
            pos += pad
        fout.write(dec)
        pos += len(dec)
        if (i + 1) % 80 == 0 or i == len(reader.tensors) - 1:
            print(f"  [{i+1}/{len(index)}] pos={pos:,} "
                  f"elapsed {time.time()-t0:6.0f}s", flush=True)
        del rec, dec

    fout.close()
    print(f"DONE: {len(index)} tensors -> {args.out} "
          f"({os.path.getsize(args.out):,} B, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
