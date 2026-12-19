#!/usr/bin/env python3
"""Compare a (rebuilt) GGUF against a saved manifest (fields + tensor
types/ne/sha256) — used when the original file itself has been deleted.
The manifest sha256s were taken from the original at encode time, and the
pack was verified byte-exact against the original, so this closes the chain:
original -> manifest == rebuilt."""
import hashlib
import json
import sys

import numpy as np
import gguf


def main():
    rebuilt_path, manifest_path = sys.argv[1], sys.argv[2]
    man = json.load(open(manifest_path))
    r = gguf.GGUFReader(rebuilt_path, "r")

    # KV fields
    fids = {f.name: f for f in r.fields.values()}
    assert set(fids) == set(man["fields"]), \
        f"KV sets differ: {set(fids) ^ set(man['fields'])}"
    for name, spec in man["fields"].items():
        f = fids[name]
        got = f.contents()
        want = spec["contents"]
        if want["kind"] == "ndarray":
            arr = np.array(want["data"], dtype=want["dtype"])
            assert isinstance(got, np.ndarray) and np.array_equal(got, arr), \
                f"KV {name} ndarray differs"
        else:
            if isinstance(got, np.ndarray):
                ok = np.array_equal(got, np.array(want["value"]))
            elif isinstance(got, list):
                ok = list(got) == list(want["value"])
            else:
                ok = got == want["value"]
            assert ok, f"KV {name}: {got!r} != {want['value']!r}"
    print(f"KV metadata: {len(man['fields'])} fields identical to original")

    # tensors
    tot = 0
    assert len(r.tensors) == len(man["tensors"])
    for t in r.tensors:
        spec = man["tensors"][t.name]
        assert int(t.tensor_type) == spec["ggml_type"], \
            (t.name, t.tensor_type, spec["ggml_type"])
        assert list(int(x) for x in t.shape) == spec["ne"], \
            (t.name, list(t.shape), spec["ne"])
        assert int(t.n_bytes) == spec["n_bytes"], t.name
        h = hashlib.sha256()
        flat = np.asarray(t.data).reshape(-1)
        for w in range(0, flat.size, 1 << 22):
            h.update(flat[w:w + (1 << 22)].tobytes())
        assert h.hexdigest() == spec["sha256"], f"{t.name}: DATA DIFFERS"
        tot += int(t.n_bytes)
        del flat
    print(f"tensors: {len(r.tensors)} — names, GGML types, ne dims and all "
          f"{tot:,} data bytes IDENTICAL to the original (sha256 chain)")
    print("RESULT: rebuilt file is byte-for-byte equivalent to the original "
          "in every tensor + all metadata")


if __name__ == "__main__":
    main()
