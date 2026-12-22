# MORPH Phase 1 — Complete, Lossless, Format-Agnostic Model Representation

MORPH represents an **entire model exactly**, regardless of the numerical formats used by its tensors.

The positional table architecture is the core. Direct computation from those tables is the eventual goal; exact representation comes first.

## Authoritative design

**Read `docs/DESIGN.md` first.** It is the corrected specification.

Key requirements:

- Complete model coverage (weights, biases, scales, zero-points, packing, metadata, tokenizer, auxiliary assets).
- Format-agnostic input (FP32/16/BF16, FP8, INT8/4, MXFP4/NVFP4, block-scaled, etc.).
- Scales and quantization parameters are first-class and use the same positional-table system.
- Exact (bit-level where defined) reconstruction. No silent conversion, no numerical-closeness substitutes.
- Three layers: Model Layer / Numerical Representation Layer / Execution Layer.
- Structural `11` marker is distinct; absence of a second-integer-position table entry places the decimal after the first digit.

## Current repository contents (Phase 1 work)

```
docs/
  DESIGN.md                 # corrected complete-model specification (authoritative)
morph/
  __init__.py
  tables.py                 # provisional table data structures
  encoder.py                # provisional value/tensor encoder
  reconstruction.py         # provisional Path A reconstruction
tests/
  test_two_digit_marker.py  # 8-value marker tests (provisional)
README.md
```

Residual old Phase-0 files and the `llama.cpp/` tree still exist at the repository root; they are being removed incrementally.

## Status

The provisional encoder/reconstructor demonstrates the positional table + `11` marker concept on a small set of values. It does **not** yet satisfy the corrected complete-model requirements.

Open work (see DESIGN.md §7 and §10):

1. Format-adapter interface
2. Complete model inventory + metadata schema
3. Scales / zero-points entering the unified table collection
4. Serialization format and versioning
5. Exact round-trip tests for mixed formats, packed low-bit data, and block-scaled tensors
6. Guarantees that no model component is silently omitted

## Restrictions

No FP32-only path, no mandatory dequantization, no lossy approximation, no conventional quantization / SVD / LoRA substitutes, no storage or speed claims before the complete representation is proven exact.
