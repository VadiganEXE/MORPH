#!/usr/bin/env python3
"""Structural + byte-for-byte comparison of two GGUF files (original vs
MORPH-rebuilt): KV metadata, tensor types, ne dims, and raw data bytes."""
import sys

import numpy as np
import gguf


def main():
    a, b = sys.argv[1], sys.argv[2]
    ra, rb = gguf.GGUFReader(a, "r"), gguf.GGUFReader(b, "r")
    assert len(ra.tensors) == len(rb.tensors), \
        f"tensor count {len(ra.tensors)} vs {len(rb.tensors)}"

    fa = {f.name: f for f in ra.fields.values()}
    fb = {f.name: f for f in rb.fields.values()}
    assert fa.keys() == fb.keys(), f"KV sets differ: {fa.keys() ^ fb.keys()}"
    for name, f in fa.items():
        if name.startswith("GGUF."):
            continue
        va, vb = f.contents(), fb[name].contents()
        if isinstance(va, np.ndarray):
            ok = np.array_equal(va, vb)
        elif isinstance(va, list):
            ok = va == list(vb)
        else:
            ok = va == vb
        assert ok, f"KV field {name} differs: {va!r} vs {vb!r}"
    print(f"KV metadata: {len(fa)} fields identical")

    tot = 0
    for ta, tb in zip(ra.tensors, rb.tensors):
        assert ta.name == tb.name, (ta.name, tb.name)
        assert ta.tensor_type == tb.tensor_type, \
            (ta.name, ta.tensor_type, tb.tensor_type)
        assert list(ta.shape) == list(tb.shape), (ta.name, ta.shape, tb.shape)
        da = np.asarray(ta.data).tobytes()
        db = np.asarray(tb.data).tobytes()
        assert da == db, f"{ta.name}: tensor bytes DIFFER"
        tot += len(da)
        del da, db
    print(f"tensors: {len(ra.tensors)} — names, GGML types, ne dims and all "
          f"{tot:,} data bytes IDENTICAL")
    print("RESULT: files are structurally and byte-for-byte equivalent "
          "in every tensor + all metadata")


if __name__ == "__main__":
    main()
