# MORPH Encoding Test Suite (Required Before Implementation)

This document freezes the tests that must pass before any further encoder or model-scale work.

All tests compare the reconstructed representation against the original at the appropriate bit-level granularity. Numerical closeness is never accepted as success.

---

## 1. Individual Value Tests

### 1.1 Positive and negative ordinary values
- 5, -5, 15, -15, 25.47, -25.47, 0.5, -0.5, 15.5, -15.5

### 1.2 Integer-width distinctions (the core of §5.3)
- 5          → one-digit integer (no second-integer-position table)
- 05         → two-digit integer, tens digit = 0, units digit = 5, marker 11 present
- 15         → two-digit integer, tens = 1, units = 5, marker 11 present
- 20         → two-digit integer, tens = 2, units = 0, marker 11 present
- 10         → two-digit integer, tens = 1, units = 0, marker 11 present

### 1.3 Fractional positions
- 5.0, 5.00, 0.5, 0.05, 0.47, 25.47, 25.470

### 1.4 Leading / trailing zeros
- Exactly how trailing fractional zeros are represented must be deterministic and documented.

### 1.5 Special floating-point values (per supported format)
- +0, -0
- +inf, -inf
- NaN (quiet / signalling if the format distinguishes them)
- Maximum / minimum finite values for each format under test

### 1.6 Structural marker collision handling
- A coordinate that legitimately needs the digit sequence that looks like “11” must still be distinguishable from the structural marker.
- The marker is never stored as two ordinary digit-1 occurrences.

---

## 2. Tensor Tests

- Single tensor, dense
- Single tensor, sparse (many zeros)
- Multiple tensors that share tables
- Different shapes and ranks
- Mixed positive / negative / zero patterns

---

## 3. Format Tests (once format adapters exist)

- FP32, FP16, BF16 bit-exact round-trip
- INT8, INT4 packed codes preserved
- FP8 (E4M3 / E5M2) bit patterns preserved
- MXFP4 / NVFP4 (or first supported block-scaled format) — codes **and** associated scales preserved and correctly associated
- A mixed-format collection (e.g. one FP16 tensor + one INT4 tensor + its scales)

---

## 4. Serialization Tests

- Deterministic serialization of a table collection
- Deserialization yields an identical collection
- Version field is present and checked

---

## 5. Negative / Failure Tests

- Unsupported format is reported, not silently converted
- Three-digit (or wider) integers beyond Phase 1 policy are rejected with a clear error
- Missing required scale association is reported

---

## 6. Acceptance Gate

No model-scale pipeline, no Path B / direct computation, and no storage or speed claims until:

1. Every test in §1 and §2 passes with bit-exact (or format-defined exact) reconstruction.
2. The table encoding rules in DESIGN.md §5.3 are the only rules used by the encoder under test.
3. The test suite itself is committed and runs in CI or an equivalent reproducible command.

Only after this gate is the first complete MORPH pipeline (read → tables → serialize → reconstruct → bit-compare) permitted.
