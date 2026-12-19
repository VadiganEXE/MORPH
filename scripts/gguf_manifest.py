#!/usr/bin/env python3
"""Capture a full manifest of a GGUF file: every KV field (name, type,
contents) and every tensor (name, GGML type, ne, sha256 of raw data bytes).
Lets the original be deleted while keeping the comparison provable."""
import hashlib
import json
import sys

import numpy as np
import gguf


def field_contents(f):
    v = f.contents()
    if isinstance(v, np.ndarray):
        return {"kind": "ndarray", "dtype": str(v.dtype),
                "data": v.tolist()}
    return {"kind": "scalar", "value": v}


def main():
    path, out = sys.argv[1], sys.argv[2]
    r = gguf.GGUFReader(path, "r")
    fields = {}
    for f in r.fields.values():
        fields[f.name] = {"types": [int(x) for x in f.types],
                          "contents": field_contents(f)}
    tensors = {}
    for t in r.tensors:
        h = hashlib.sha256()
        data = np.asarray(t.data)
        flat = data.reshape(-1)
        for w in range(0, flat.size, 1 << 22):
            h.update(flat[w:w + (1 << 22)].tobytes())
        tensors[t.name] = {"ggml_type": int(t.tensor_type),
                           "ne": [int(x) for x in t.shape],
                           "n_bytes": int(t.n_bytes),
                           "sha256": h.hexdigest()}
    json.dump({"fields": fields, "tensors": tensors},
              open(out, "w"), indent=0)
    print(f"manifest: {len(fields)} fields, {len(tensors)} tensors -> {out}")


if __name__ == "__main__":
    main()
