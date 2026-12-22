# MORPH Execution Architecture

This document describes how the universal table representation is turned into architecture-specific execution without materializing full weight tensors.

Storage format and execution format are independent. Changing a kernel or compile strategy must not require rewriting the stored model.

---

## 1. Separation of Concerns

| Concern              | Responsibility                                      |
|----------------------|-----------------------------------------------------|
| Table storage        | Define each reusable numerical component once       |
| Table layering       | Define how components combine into exact values     |
| Occurrence mapping   | Identify tensor coordinates / model regions         |
| Execution plan       | Fastest evaluation strategy for a given architecture|

---

## 2. Scale Association Metadata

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

Supports:

- Architecture A — no scales (weight tables → occurrence maps → computation)
- Architecture B — one scale per block of any size
- Architecture C — hierarchical or irregular grouped scales

A scale may cover 16, 32, 64, 128, or any other number of weights, including multidimensional and irregular groupings.

---

## 3. Direct Evaluation Goal

Linear layer:

```text
y_i = Σ_j x_j W_ij
```

Block-scaled form:

```text
y_i = Σ_b s_b ( Σ_{j ∈ b} x_j q_ij )
```

The inner accumulation can occur before the shared scale is applied, enabling reuse of the scale operation when many weights share a scale.

---

## 4. Composition Rule (Frozen)

When multiple tables claim the same coordinate they belong to the same weight and combine by **positional arithmetic**:

- Digit / component value is carried by the table ID (`1`, `02`, `004`, `0003`, `05`, …).
- Place is carried by the table ID (leading zeros / structure).
- The structural marker `11` on a second-integer-position table signals two-digit integer width; the digit itself remains the one named by that table ID.

There is no separate bit-field overlay step. Reconstruction and execution both compose the value from the set of tables that hit the coordinate.

---

## 5. Execution Compiler Pipeline

```text
Serialized MORPH representation
        ↓
Architecture analyzer
  (formats, scale layouts, dimensions, grouping, packing)
        ↓
Execution-plan compiler
  (reorder occurrences, tile-local indices, group shared components,
   resolve scale associations)
        ↓
Fused table-compute kernel
  (evaluate components, compose values via positional arithmetic,
   apply scales, accumulate)
```

Compiled plans may be cached so analysis cost is not paid on every inference pass.

---

## 6. Execution Strategies

| Strategy                  | Best use                                      |
|---------------------------|-----------------------------------------------|
| Dense tile traversal      | High-density occurrence maps                  |
| Sparse occurrence traversal | Low-density components                      |
| Shared-scale accumulation | Many weights use the same scale               |
| Tile-local lookup         | Heavy component reuse within a tile           |

---

## 7. Performance Constraints (GPU)

Priorities:

- Contiguous tile-local occurrence data
- Coalesced memory access
- Shared component lookup within a warp / thread block
- Fused composition, scale application, and accumulation
- No global intermediate weight tensor
- No unnecessary FP32 conversion
- Accumulation semantics matching the source format

A compact representation is not automatically a fast representation. Random table lookups can lose to optimized native GEMM. Direct table execution wins only when saved memory traffic and component reuse outweigh decoding overhead. Benchmarks against native kernels are mandatory.

---

## 8. Implementation Order for the Execution Engine

1. Universal table and occurrence format (frozen in DESIGN.md).
2. Scale association metadata supporting arbitrary grouping.
3. CPU reference executor that computes directly from tables using positional composition.
4. Tile compiler that produces optimized execution layouts.
5. Benchmarks of table-native execution vs conventional tensor execution.
6. GPU kernels only after the CPU executor proves composition and scale semantics.
