# MORPH

MORPH tests lossless positional-rule representations for matrices of 4-bit codes.

## Representation

Each of the 16 possible 4-bit values has an exact membership set over flattened
matrix coordinates. The set encoder selects the smallest of three exact forms:
delta-coded sparse positions, per-row runs, or a packed bitmap; empty and full
sets have constant representations. All 16 sets must be disjoint and cover every
coordinate. Decoding rejects overlaps, gaps, malformed payloads, and invalid
indices.

The serialized bundle includes the class rules, matrix shapes, expert references,
and scale bytes. The baseline comparison is packed 4-bit codes plus scale bytes.
No scale data is discarded.

## Tests

```sh
python -m unittest discover -s tests -v
python benchmarks/benchmark_10_experts.py
python benchmarks/benchmark_10_experts.py --patterned
```

GitHub Actions runs exact round-trip tests and two small 10-expert synthetic
benchmarks on every push and pull request to `main`.

## Important limits

The benchmark currently generates synthetic matrices. The default shape
(3072 x 3584) is a requested test shape, not a claim that it matches a verified
Kimi tensor. No real Kimi checkpoint reader is included yet. Real validation
requires inspecting the actual checkpoint metadata and tensor layout, then
running the same exactness and byte-count comparison on ten actual expert
matrices from a consistent projection.

The method is lossless but not guaranteed to compress random-looking data.
For random class memberships, sparse positions, row runs, or bitmaps can exceed
the packed 4-bit baseline. The benchmark reports the actual result rather than
assuming positional equations will win.
