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

A table stores the positions (coordinates) at which its component occurs, together with any structural payload required by that position (see §5.3).

The ordinary numerical component value is **not** repeated for every occurrence; it is identified by the table itself.

### 5.3 Structural 11 Marker, Digit Identity, and Decimal Placement (Frozen)

#### Example: 25.47

| Component                  | Table ID | What is recorded at the coordinate |
|----------------------------|----------|------------------------------------|
| First integer position     | `2`      | ordinary occurrence of digit 2     |
| Second integer position    | `05`     | structural marker **11**           |
| First fractional position  | `4`      | ordinary occurrence of digit 4     |
| Second fractional position | `07`     | ordinary occurrence of digit 7     |

Key rules:

1. **Table ID** identifies the numerical component **and** its positional significance.  
   - `2`   = digit 2 at the first integer position.  
   - `05`  = digit 5 at the second integer position (the leading zero marks “second integer position”).  
   - `4`   = digit 4 at the first fractional position.  
   - `07`  = digit 7 at the second fractional position.

2. **When the second integer position is used**, the occurrence recorded in that table is the structural marker **11**, not an ordinary digit occurrence.  
   The marker tells the decoder “this coordinate has a two-digit integer; the digit identity is already given by the table ID (`05` means the units digit is 5).”

3. **If there is no entry in any second-integer-position table for a coordinate**, the decoder places the decimal point after the first integer digit.

4. The marker `11` is a distinct structural symbol. It is never interpreted as two ordinary occurrences of the digit 1.

#### How the three critical questions are answered

**Digit identity when the occurrence is the marker 11**  
The table ID itself carries the digit.  
For the second integer position of 25.47 the table is `05`. The occurrence payload is the marker `11`.  
The decoder therefore knows: “units digit = 5, and the integer width is two digits.”  
There is no need to store the digit value again inside the occurrence.

**Decimal placement / distinguishing 5, 05, 5.0, 0.5, 15, 15.5**

| Value | Tables that claim the coordinate                          | Interpretation                          |
|-------|-----------------------------------------------------------|-----------------------------------------|
| 5     | `5`                                                       | one-digit integer, no fractional digits |
| 05    | `0` (first int) + `05` with marker 11                     | two-digit integer whose tens digit is 0 |
| 5.0   | `5` + explicit fractional zero tables if required by policy | one-digit integer + fractional zeros    |
| 0.5   | `5` at first fractional place (table `05` or equivalent)  | zero integer part, fractional 5         |
| 15    | `1` + `05` with marker 11                                 | two-digit integer 15                    |
| 15.5  | `1` + `05` with marker 11 + `5` at first fractional place | two-digit integer + one fractional digit|

Exact policy for whether trailing fractional zeros are emitted is part of the canonical representation (to be fixed in the test suite). The presence or absence of a second-integer-position table + marker is what distinguishes one-digit from two-digit integers.

**Binary exactness (FP16, BF16, FP32, FP8, INT4, MXFP4, …)**

Decimal positional decomposition of a value that has already been converted to a Python float **cannot** guarantee bit-exact reconstruction of arbitrary binary formats.

Therefore the Numerical Representation Layer does **not** start from a decimal rendering of a float. It starts from the **raw payload** supplied by the Model Layer / format adapter:

- For IEEE-like formats the adapter may expose the bit pattern (sign, exponent, mantissa fields) or a lossless digitization in a chosen radix that covers the format exactly.
- For packed low-bit formats (INT4, FP4, MXFP4, …) the adapter exposes the packed codes and the associated scale/zero-point tensors without dequantizing.
- The positional tables then operate on those native components (or on a lossless intermediate that the adapter defines).

If a lossless mapping from a given format into the positional table system has not yet been defined, the format is listed as **unsupported** and must not be silently converted.

This is the only way the exact-reconstruction requirement in §4 can be satisfied for mixed-format models.

### 5.4 Integer Width and Decimal Position Are Explicit

Integer width and the location of the decimal point are determined solely by which tables claim a coordinate and by the presence or absence of the structural marker. They are never inferred from a floating-point magnitude.

### 5.5 Scales Use the Same System

Scale values, zero-points, and any other numerical metadata enter the **same** unified table collection. They are not stored in a separate conventional compression system.

### 5.6 Prohibited Substitutes

Do not replace the positional table architecture with conventional quantization, SVD, LoRA, codebooks, or any other unrelated representation.

---

## 6. Three Architectural Layers

### A. Model Layer

Responsible for representing the complete model:

- Model configuration
- Tensor inventory
- Tensor relationships
- Tensor metadata (shape, stride, layout, dtype/format identifier)
- Tokenizer and auxiliary assets
- Format identification

See `docs/MODEL_LAYER.md` for the inventory schema and format-adapter contract.

### B. Numerical Representation Layer

Responsible for MORPH’s actual positional representation:

- Unified tables
- Table identifiers
- Occurrence positions and structural markers
- Scale and zero-point representation
- Tensor boundaries
- Serialization and versioning

### C. Execution Layer

Reserved for future direct computation from tables without reconstructing dense weight tensors.

Do not implement speculative execution optimizations before exact representation and reconstruction are proven.

---

## 7. Phase 1 Deliverables (Corrected)

1. This design document (complete-model specification) — **updated**.
2. Format-adapter interface — defined in `docs/MODEL_LAYER.md`.
3. Complete model inventory and metadata schema — defined in `docs/MODEL_LAYER.md`.
4. Definition of how scales and zero-points enter the unified table collection — pending.
5. Serialization format and versioning — pending.
6. Encoder and reconstruction architecture updated to the frozen table rules — pending (after tests).
7. Exact round-trip tests for individual values and tensors — **next**.
8. Tests for mixed numerical formats, packed low-bit data, and block-scaled formats — after 7.
9. Tests proving scales remain associated with their values — after 7.
10. Tests ensuring no model components are silently omitted — after Model Layer implementation.
11. Documentation of unsupported formats and failure behavior — ongoing.

---

## 8. Required Validation Progression

Test progressively, comparing at bit-level granularity where the format defines bits:

1. Individual numerical values (including the distinctions in §5.3)
2. Individual tensors
3. Multiple tensors sharing unified tables
4. Mixed-format tensor collections
5. Block-scaled tensors
6. Complete model reconstruction

Also verify model metadata, tensor inventory, and auxiliary assets.

No model-scale implementation until every supported value/tensor test reconstructs its original representation exactly.

---

## 9. Important Restrictions

- No FP32-only architecture
- No mandatory dequantization
- No forced conversion to another dtype
- No lossy approximation
- No conventional quantization / SVD / LoRA substitute
- No storage-reduction claims before measuring the complete serialized model
- No direct-compute claims before benchmarking the complete execution path
- No silently ignored tensors or metadata

---

## 10. Current Repository State

Present on main:

- `docs/DESIGN.md` (this document)
- `docs/MODEL_LAYER.md`
- Provisional `morph/` package (tables / encoder / reconstruction) that still reflects the older float-centric approach
- `tests/test_two_digit_marker.py` (provisional)
- Residual old Phase-0 files and `llama.cpp/` tree

The provisional encoder will be replaced once the encoding test suite defined by this specification is in place and green.

---

## 11. Final Acceptance Criterion

MORPH must be a lossless, format-agnostic representation of an entire model.

The input model — whether it contains full-precision weights, quantized weights, packed low-bit values, block scales, or mixed formats — must be representable and exactly reconstructable.

The positional table architecture remains the core of MORPH.

Direct computation from that representation is the eventual execution objective; correctness of the complete representation comes first.
