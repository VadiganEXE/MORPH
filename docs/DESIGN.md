# MORPH Phase 1 — Corrected Specification

## Complete, Lossless, Format-Agnostic Model Representation

MORPH represents an **entire model exactly**, regardless of the numerical formats used by its input tensors.

The input model is the source of truth. MORPH must not assume FP32, FP16, or any particular quantization format.

MORPH must represent everything necessary to:

1. Reconstruct the original model **exactly** (bit-identical where the format defines bits).
2. Eventually execute directly from the MORPH representation without first materializing conventional weight tensors.

This document supersedes the previous provisional design.

---

## 1. Complete Model Coverage

MORPH must account for the entire model, not only primary weight matrices.

Required inventory categories:

- Every weight tensor
- Biases and other numerical parameters
- Quantization scales and scale tensors
- Zero-points where applicable
- Block-level and group-level scaling metadata
- Packed low-bit representations
- Tensor shapes, strides, layouts, and associations
- Model architecture and configuration metadata
- Other numerical tensors required for execution
- Tokenizer and auxiliary model assets required to reproduce a deployable model

**Rule:** Do not silently omit unsupported tensors or files. Create an explicit inventory of every input model component and record how MORPH represents it. Unsupported components must be reported, never converted and claimed lossless.

---

## 2. Format-Agnostic Input

MORPH must accept models regardless of their existing numerical format.

Examples (not exhaustive):

- FP32, FP16, BF16
- FP8 variants (E4M3, E5M2, …)
- INT8, INT4
- FP4 and other FPx4 variants
- MXFP4, NVFP4
- Block-scaled and group-scaled formats
- Future formats via extensible input adapters

**Restrictions:**

- Do not convert all inputs to FP32 as an intermediate representation.
- Do not force quantization or dequantization before MORPH encoding.
- Do not assume all formats use the same scale layout or encoding.

---

## 3. Scales and Quantization Information Are First-Class

Scales are first-class numerical components of MORPH.

The representation must support:

- Global scales
- Per-channel scales
- Per-group scales
- Per-block scales
- Hierarchical scales
- Scale tensors that themselves use different numerical formats
- Zero-points and other quantization parameters

Every scale must retain its association with the values it governs.

Example: an MXFP4 tensor must not be represented as FP4 codes alone. Its associated block scales and scale encoding must also be represented inside the same MORPH system.

Do not flatten hierarchical scale relationships into an assumed single scale.

Scales themselves are encoded using the same positional-table system as any other numerical data.

---

## 4. Exact Reconstruction Requirement

Given an input model M, MORPH encoding E(M), and reconstruction R:

```
R(E(M)) must reproduce M exactly.
```

Exactness means:

- Identical numerical bit patterns
- Identical packed low-bit codes
- Identical scale representations
- Identical quantization metadata
- Identical tensor shapes and layouts
- Identical model configuration and required auxiliary assets

Where a format requires special packing, padding, or ordering, preserve it.

**Numerical closeness is never a substitute for exactness.**

If an input format is unsupported, report it explicitly. Never silently convert it into a different format and claim lossless reconstruction.

---

## 5. Positional Table Architecture (Mandatory Core)

The existing MORPH positional concept remains mandatory and is refined as follows.

### 5.1 Table Identity

- Every numerical component gets its own table.
- Table identifiers encode both the numerical component and its positional significance.
- Leading zeros in identifiers are meaningful (they distinguish place).
- Tables are unified and stitched into one shared collection.
- Boundaries and tensor associations are explicit.

### 5.2 Occurrence Data

A table stores only the positions (coordinates) at which its component occurs. The numerical value itself is not repeated per occurrence.

### 5.3 Structural 11 Marker and Decimal Placement (Clarified)

- Each integer digit position is represented by its own table entry.
- When a weight has a **two-digit integer portion**, the second integer-position table receives the digit (keys of the form `01`, `02`, …, `05`, etc.) **and** the structural marker `11` is recorded for that coordinate.
- The marker `11` is a distinct structural symbol. It is **not** two ordinary occurrences of the digit 1.
- **If there is no entry in the second integer-position table for a given weight**, the decimal point is automatically placed after the first digit.

This rule makes integer width and decimal placement explicit via the presence or absence of second-position table data + the marker, rather than by guessing from a floating-point value.

### 5.4 Integer Width and Decimal Position Are Explicit Metadata

Integer width and the location of the decimal point are not inferred from a Python float. They are determined by which tables claim the coordinate and by the presence/absence of the structural marker.

### 5.5 Scales Use the Same System

Scale values, zero-points, and any other numerical metadata enter the **same** unified table collection. They are not stored in a separate conventional compression system.

### 5.6 Prohibited Substitutes

Do not replace the positional table architecture with:

- Conventional quantization
- SVD
- LoRA
- Codebooks
- Any other unrelated representation

---

## 6. Three Architectural Layers

The implementation is separated into three independently testable layers.

### A. Model Layer

Responsible for representing the complete model:

- Model configuration
- Tensor inventory
- Tensor relationships
- Tensor metadata (shape, stride, layout, dtype/format identifier)
- Tokenizer and auxiliary assets
- Format identification

### B. Numerical Representation Layer

Responsible for MORPH’s actual positional representation:

- Unified tables
- Table identifiers
- Occurrence positions
- Structural markers
- Scale and zero-point representation
- Tensor boundaries
- Serialization and versioning

### C. Execution Layer

Reserved for future direct computation.

It must eventually consume MORPH tables directly without first reconstructing conventional dense weight tensors.

**Do not implement speculative execution optimizations before exact representation and reconstruction are proven.**

---

## 7. Phase 1 Deliverables (Corrected)

Update the current repository (do not create a disconnected prototype).

Required work:

1. This design document (complete-model specification).
2. Define a format-adapter interface.
3. Define the complete model inventory and metadata schema.
4. Define how scales and zero-points enter the unified table collection.
5. Define the serialization format and versioning.
6. Update the encoder and reconstruction architecture accordingly.
7. Add exact round-trip tests.
8. Add tests for models containing mixed numerical formats.
9. Add tests for packed FP4/INT4 data and block-scaled formats.
10. Add tests proving scales remain correctly associated with their corresponding values.
11. Add tests ensuring no model components are silently omitted.
12. Document unsupported formats and failure behavior.

---

## 8. Required Validation Progression

Test progressively:

1. Individual numerical values
2. Individual tensors
3. Multiple tensors sharing unified tables
4. Mixed-format tensor collections
5. Block-scaled tensors
6. Complete model reconstruction

For every test, compare the reconstructed representation against the original at the appropriate bit-level granularity.

Also verify model metadata, tensor inventory, and auxiliary assets.

Do not claim complete model support based on testing only a few hand-picked numbers.

---

## 9. Important Restrictions

- No FP32-only architecture
- No mandatory dequantization
- No forced conversion to another dtype
- No lossy approximation
- No conventional quantization substitute
- No SVD or LoRA substitute
- No storage-reduction claims before measuring the complete serialized model
- No direct-compute claims before benchmarking the complete execution path
- No silently ignored tensors or metadata

---

## 10. Current Repository State and Conflicts

### Present on main (as of this document)

- `morph/` package with provisional tables / encoder / reconstruction
- `tests/test_two_digit_marker.py` (8 hand-picked values)
- Residual old Phase-0 files (codecs, packers, llama.cpp tree, etc.)

### Conflicts with the corrected requirements

1. The current encoder assumes ordinary Python floats and extracts decimal digits. It does not yet handle packed low-bit formats, scales, zero-points, or format-specific packing.
2. Integer width is still partially forced via `encode_value_explicit` rather than being fully driven by the presence/absence of second-position tables + marker as clarified above.
3. There is no Model Layer inventory or format-adapter interface yet.
4. There is no serialization format or versioning yet.
5. There are no mixed-format, block-scaled, or complete-model tests yet.
6. Residual old files pollute the repository root.

These conflicts will be resolved in small, reviewable commits after this design is accepted.

---

## 11. Final Acceptance Criterion

MORPH must be designed as a lossless, format-agnostic representation of an entire model.

The input model — whether it contains full-precision weights, quantized weights, packed low-bit values, block scales, or mixed formats — must be representable and exactly reconstructable.

The positional table architecture remains the core of MORPH.

Direct computation from that representation is the eventual execution objective, but correctness of the complete representation comes first.
