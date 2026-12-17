# MORPH

MORPH losslessly encodes matrices of 4-bit codes as exact positional membership
sets. Every coordinate belongs to exactly one of the 16 code-value sets.

## Current binary codec

- One source pass classifies coordinates into 16 sorted buckets.
- Each class chooses among empty/full constants, delta-coded sparse indices,
  per-row runs, a packed bitmap, and a periodic residue tile with exact
  exception flips.
- Periodic rules encode a repeating (row mod period, column mod period) tile.
  Candidate periods are currently 1, 2, 4, 8, and 16 on each axis.
- Bundle and expert records are binary. The previous JSON + hexadecimal
  representation has been removed.
- Scale bytes are carried verbatim in each expert record.
- Decoder rejects overlaps, missing coordinates, malformed records, and
  trailing bytes.

This is exact storage, not lossy numeric approximation. It does not guarantee
compression for random-looking matrices; those should fall back to the cheapest
available exact representation, even if that remains larger than packed MXFP4.

## Run tests

```sh
python -m unittest discover -s tests -v
python benchmarks/benchmark_10_experts.py --rows 128 --cols 160 --experts 10
python benchmarks/benchmark_10_experts.py --rows 128 --cols 160 --experts 10 --patterned
```

## Benchmark status and limitations

The current benchmark creates synthetic uniform-random and synthetic periodic
matrices. It is not a Kimi checkpoint test. The dimensions used by the default
benchmark are configurable and must not be assumed to match any particular
Kimi tensor.

Real validation still requires:
1. Identify the exact Kimi checkpoint and inspect its safetensors index/config.
2. Verify the actual expert projection tensor names, dimensions, nibble ordering,
   scale dtype, scale block geometry, and scale tensor layout.
3. Load ten real expert matrices from one consistent projection.
4. Compare complete original packed code + scale bytes against complete MORPH
   bundle bytes, and verify exact decode of both codes and scales.

The synthetic scale generator currently uses one byte per 32 codes only as a
placeholder benchmark layout. It is not a claim about the checkpoint's actual
scale encoding.
