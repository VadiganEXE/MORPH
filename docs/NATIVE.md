# MORPH Native Binary Exactness

## Relationship to frozen positional tables

The positional table architecture (DESIGN.md) remains the canonical numerical representation.

The **permanent MORPH artifact** must be reconstructable from tables and required metadata alone. Original packed payloads may be retained only temporarily for verification.

## Three explicit states

| State | Meaning |
|-------|---------|
| **Verification** | Original native payload retained temporarily for byte-level comparison. Not part of the permanent artifact. |
| **Table-native** | Tables + metadata contain sufficient information for exact reconstruction. Native payload may be discarded. |
| **Unsupported** | Table encoding cannot yet represent this format/value exactly. Must be reported; never silently substituted. |

### Rules

1. After encoding, a tensor is **Table-native** only if reconstruction from tables alone matches the source payload (bit-exact where the format defines bits, or exact within the declared numerical domain).
2. **Verification** payloads are optional and must be droppable without breaking reconstruction for Table-native tensors.
3. Formats/values that fail table-native promotion remain **Unsupported** (or stay in Verification during development) and must appear in inventory reports.
4. Storage-reduction claims apply only to Table-native content with verification payloads removed.

## Acceptance test (mandatory)

```text
encode(source) → tables + optional verification payload
discard verification payload
reconstruct from tables + metadata only
compare to source
```

If this passes, MORPH has replaced the original representation rather than duplicating it.

## Dual-track during development

| Track | Role |
|-------|------|
| Native payload | Temporary verification; bit-exact oracle |
| Table track | Permanent component representation |

Native payloads must not remain a permanent dependency for formats claimed as Table-native.

## Format status

| Format | Table-native path | Notes |
|--------|-------------------|-------|
| INT8 / UINT8 | yes | integer digits |
| INT4 packed | yes | integer codes + packing metadata |
| FP32 finite | yes within decimal domain | NaN/Inf via special tables or unsupported |
| FP16 finite | staged | specials need explicit bit tables |
| BF16 finite | staged | same |
| FP8 / FP4 / MXFP4 / NVFP4 | unsupported | registry only |

## ScaleAssociation

Unchanged: explicit associations, no assumed fixed block size. Scales use the same table representation. Scale-aware reconstruction is part of Table-native promotion for quantized formats.
