# MORPH Phase 1 — Corrected Specification

## Complete, Lossless, Format-Agnostic Model Representation

MORPH represents an **entire model exactly**, regardless of the numerical formats used by its input tensors.

The input model is the source of truth. MORPH must not assume FP32, FP16, or any particular quantization format.

MORPH must represent everything necessary to:

1. Reconstruct the original model **exactly** (bit-identical where the format defines bits).
2. Eventually execute directly from the MORPH representation without first materializing conventional weight tensors.

This document supersedes previous provisional designs.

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

Examples (not exhaustive): FP32, FP16, BF16, FP8 (E4M3/E5M2), INT8, INT4, FP4, MXFP4, NVFP4, block-scaled and group-scaled formats, and future formats via extensible adapters.

**Restrictions:**

- Do not convert all inputs to FP32 as an intermediate representation.
- Do not force quantization or dequantization before MORPH encoding.
- Do not assume all formats use the same scale layout or encoding.

---

## 3. Why the Representation Is Expected to Be Compact

In a conventional tensor every element costs its full storage width (2 bytes for FP16, 1 byte for INT8, etc.).

MORPH inverts this:

- Every distinct **digit + place** combination becomes one shared table (`1`, `01`, `001`, `5`, `05`, `005`, `8`, `08`, `-5`, …).
- Inside each table only the **coordinates** where that component appears are stored.
- Each occurrence can ultimately be reduced to a single bit (or a compact index) rather than a full numeric value.
- Because the same digit at the same place is common across a model, one table serves many locations.

The original format still matters for how the Model Layer extracts components, but once the data is in tables the dominant storage cost is the occurrence information, not the source element width. Metadata and table headers add overhead, yet the design targets roughly an 8× reduction (or better) relative to naïve per-element storage once occurrences are bit-packed.

Negatives appear only on the leading integer digit; later places are never negative.

---

## 4. Exact Reconstruction Requirement

Given an input model M, MORPH encoding E(M), and reconstruction R:

```
R(E(M)) must reproduce M exactly.
```

Exactness means identical numerical bit patterns, packed codes, scale representations, quantization metadata, tensor shapes/layouts, model configuration, and required auxiliary assets.

**Numerical closeness is never a substitute for exactness.**

If a format is unsupported it must be reported; it must never be silently converted.

---

## 5. Four-Level Architecture

The representation is organized into four levels. Storage is universal; execution is architecture-specific.

### 5.1 Global Component Dictionary

Unique numerical components and their positional identities.

- Shared across models when the component + place are identical.
- Table ID encodes both the digit/component and its place (leading zeros are meaningful).
- Examples: `1`, `01`, `001`, `5`, `05`, `005`, `8`, `08`, `-5`, `-1`.

### 5.2 Layer Definitions and Composition Rule (Frozen)

Rules that describe how components combine to form an exact numerical value.

Each table must identify:

- Its numerical component
- Its positional significance
- Its occurrence information
- Its composition rule with other tables
- Its applicable model / expert / tensor / region

**Composition rule (frozen):**  
When multiple tables claim the **same coordinate**, those components belong to the **same weight**. They combine by **positional arithmetic**.

- The digit (or component value) is carried by the **table ID** itself (`1`, `02`, `004`, `0003`, `05`, …).
- The place is also carried by the table ID (leading zeros / identifier structure).
- Overlap at a coordinate is expected and required; it is how a multi-place number is assembled.

Example: tables `1`, `02`, `004`, and `0003` all claim the same coordinate.

| Table ID | Digit | Place significance (from ID) |
|----------|-------|------------------------------|
| `1`      | 1     | first integer position       |
| `02`     | 2     | second integer position      |
| `004`    | 4     | first fractional position    |
| `0003`   | 3     | second fractional position   |

Together they define the exact value at that coordinate (subject to the two-digit marker rule when a second-integer-position table is present). There is no separate bit-field overlay step; the value is the positional composition of the digits named by the tables that hit the coordinate.

The structural marker `11` (see §6.2) is the only exception: when present on a second-integer-position table it signals integer width; the digit itself remains the one named by that table’s ID.

### 5.3 Occurrence Maps

Model-specific mappings:

```
Model → expert → tensor → coordinate
```

Occurrence maps remain model-specific even when the global component dictionary is shared. Two models can reuse identical tables without sharing tensor coordinates.

Zeros are not silently dropped. If a zero occupies a place that affects value or decimal placement, it has its own table entry so its position is known. A table whose component is zero still records the coordinates of those zeros; the position of the last relevant zero is significant, exactly as for any other digit.

### 5.4 Architecture-Specific Execution Plan

The way tables are grouped, traversed, and evaluated depends on the model’s tensor formats and scale architecture. The storage format is independent of the execution format; the execution plan can be changed without rewriting the stored model.

See `docs/EXECUTION.md` for strategies, the execution compiler, and tile layouts.

---

## 6. Positional Table Rules (Frozen Core)

### 6.1 Table Identity and Occurrence

- Every numerical component + place gets its own table.
- The ordinary component value is identified by the table itself; it is not repeated per occurrence.
- Occurrences ultimately aim for bit-level (or compact index) representation.

### 6.2 Structural 11 Marker and Decimal Placement

Example for **25.47** / **15.40**:

| Component                  | Table ID | What is recorded at the coordinate |
|----------------------------|----------|------------------------------------|
| First integer position     | `2` or `1` | ordinary presence (1 bit)        |
| Second integer position    | `05`     | structural marker **11**           |
| First fractional position  | `4`      | ordinary presence                  |
| Further fractional zeros   | zero tables | presence so position is not lost |

Rules:

1. Table ID carries digit identity and place.
2. When the second integer position is used, the occurrence payload in that table is the structural marker `11`. The marker means “two-digit integer”; the digit itself is already known from the table ID.
3. If no second-integer-position table claims the coordinate, the decimal point is placed after the first integer digit.
4. The marker `11` is never interpreted as two ordinary digit-1 occurrences.
5. Negatives appear only on the leading integer digit.

### 6.3 Binary Exactness

The Numerical Representation Layer does **not** start from a decimal rendering of a Python float. It starts from the raw payload supplied by the Model Layer / format adapter. Decimal decomposition alone cannot guarantee bit-exact reconstruction of arbitrary binary formats. Unsupported formats are reported, never silently converted.

---

## 7. Scale Association Hierarchy

Scales are first-class and use the same component-table representation. Their relationship to weights is described by explicit association metadata, not by an assumed fixed block size.

```text
ScaleAssociation {
    tensor_id
    scale_table_id
    scale_format
    coordinate_domain
    grouping_dimensions
    group_shape
    group_stride
    mapping
    composition_order
}
```

This structure supports:

- No scales (Architecture A)
- One scale per block of any size (Architecture B)
- Hierarchical or irregular grouped scales (Architecture C)

A scale may cover 16, 32, 64, 128, or any other number of weights, including multidimensional and irregular groupings. The association tells the execution engine which weights the scale governs and in what order composition occurs.

Do not flatten hierarchical scale relationships into a single assumed scale.

---

## 8. Direct Execution Goal

The long-term objective is to evaluate

```text
y_i = Σ_j x_j W_ij
```

(and the block-scaled analogue) directly from tables without materializing a full weight matrix.

For block-scaled forms:

```text
y_i = Σ_b s_b ( Σ_{j ∈ b} x_j q_ij )
```

the inner accumulation can occur before the shared scale is applied, enabling reuse of the scale operation.

Execution is produced by a compiler that turns the serialized tables into architecture-specific plans (dense tile traversal, sparse occurrence traversal, bit-plane composition, shared-scale accumulation, tile-local lookup, etc.). Plans may be cached. Storage format and execution format remain independent.

**Performance note:** Compact storage does not automatically yield fast execution. Random table lookups can be slower than optimized native GEMM. Winning requires contiguous tile-local data, coalesced access, component reuse, fused composition/scale/accumulation, and no unnecessary format conversions. Benchmarks against native kernels are mandatory before any performance claims.

---

## 9. Three Implementation Layers (Mapping to the Four-Level Architecture)

| Implementation Layer              | Corresponds to                          |
|-----------------------------------|-----------------------------------------|
| Model Layer                       | Inventory + format adapters             |
| Numerical Representation Layer    | Global dictionary + layer definitions + occurrence maps + serialization |
| Execution Layer                   | Architecture-specific execution plans and kernels |

Exact representation and reconstruction must be proven before execution optimizations are pursued.

---

## 10. Phase 1 Priorities (Ordered)

1. ~~Freeze the composition rule~~ — **done** (positional arithmetic; digit in table ID).
2. Complete the encoding test suite (`docs/ENCODING_TESTS.md`) and make it green under the frozen table rules.
3. Define serialization format and versioning.
4. Implement scale association metadata and prove scale–value associations survive round-trip.
5. Implement a CPU reference executor that computes directly from tables.
6. Only then: tile compiler, benchmarks against conventional tensors, and later GPU kernels.

---

## 11. Important Restrictions

- No FP32-only architecture
- No mandatory dequantization
- No forced conversion to another dtype
- No lossy approximation
- No conventional quantization / SVD / LoRA substitute
- No storage-reduction claims before measuring the complete serialized model
- No direct-compute claims before benchmarking the complete execution path
- No silently ignored tensors or metadata
- Storage format must remain independent of any particular execution kernel

---

## 12. Final Acceptance Criterion

MORPH must be a lossless, format-agnostic representation of an entire model.

The input model — whether it contains full-precision weights, quantized weights, packed low-bit values, block scales, or mixed formats — must be representable and exactly reconstructable.

The positional table architecture remains the core. Direct computation from that representation is the eventual execution objective; correctness of the complete representation comes first.
