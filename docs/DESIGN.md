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

See prior sections. Composition rule remains **positional arithmetic**; digit lives in the table ID.

### Tensor representation states (see docs/NATIVE.md)

| State | Meaning |
|-------|---------|
| Verification | Native payload retained temporarily |
| Table-native | Tables alone reconstruct exactly |
| Unsupported | Cannot table-encode yet |

Permanent artifact = tables + metadata only.

---

## 6. Positional Table Rules (Extended Grammar)

### 6.1 Integer width

| Width | Places | Marker payload | Fractional places start at |
|-------|--------|----------------|----------------------------|
| 1 | place 0 | none | 2 |
| 2 | place 0 (tens), place 1 (units) | `11` on place 1 | 2 |
| 3 | place 0 (hundreds), place 1 (tens), place 2 (units) | `111` on place 1; `int` on place 2 | 3 |

- Width 1 and 2 semantics are unchanged from the original freeze.
- Width 3 enables the full INT8 range (−128…127).
- Marker `11` / `111` is structural; never interpreted as ordinary digit-1 runs.
- Negatives appear only on the leading integer digit (place 0).

### 6.2 Table identity and occurrence

- Every numerical component + place gets its own table.
- Occurrences ultimately aim for bit-level representation.
- Zeros that affect width or decimal placement are recorded.

### 6.3 Binary exactness

The Numerical Representation Layer starts from the raw payload supplied by the Model Layer / format adapter when available. Decimal decomposition is exact within the declared place budget; values outside the budget raise `UnsupportedPrecisionError`.

---

## 7–12

Scale associations, direct execution goals, implementation layers, priorities, restrictions, and acceptance criteria remain as previously specified. Encoding/execution/reconstruction remain separate capabilities.

**Phase priority:** establish Table-native exactness across complete native formats before storage optimization or execution kernels.
