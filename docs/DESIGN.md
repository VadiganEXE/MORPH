# MORPH Phase 1 — Design Notes & Open Issues

## Committed Implementation (current)

The following files are now on `main`:

- `morph/tables.py` — TableId, Table, OccurrenceList, TensorMeta, MorphTableCollection
- `morph/encoder.py` — encode_value / encode_value_explicit / encode_tensor
- `morph/reconstruction.py` — Path A reconstruct_value / reconstruct_tensor
- `tests/test_two_digit_marker.py` — required 8-value round-trip

The hand-picked tests (5, 05, 15, 17, 20, 10, -3, -15) currently pass under the conventions below.

## Known Design Issues (must resolve before Path B)

### 1. "05" vs "5" is not inherent in a float

Numerically `05 == 5`. A floating-point value does not carry an "integer width" flag.  
If the representation must preserve the original number of integer positions, that information has to be **explicit metadata** supplied at encode time (or derived from a fixed global policy), not inferred from the Python float.

Current workaround: `encode_value_explicit(..., integer_digits=2)` forces the two-digit path. This is provisional.

### 2. The "11" marker must be a distinct symbol

The marker must not be confusable with two ordinary digit-1 occurrences.  
It is currently stored as the special table key `"11"` with `is_marker=True`.  
A concrete binary / two-bit encoding of the marker still needs to be defined for the eventual serializer.

### 3. Canonical representation, precision, sign, zero

Before expanding:

- Define a **canonical** digit decomposition for every supported input number.
- Explicitly encode integer width and the location of the decimal point.
- Define how negative values and pure zero are represented (including whether zero produces any occurrence data).
- Fix decimal precision and the rounding mode used when extracting digits from binary floats.

### 4. Randomized correctness is mandatory

The eight hand-picked values are necessary but not sufficient.  
Phase 1 is not complete until randomized tensors (positive/negative, sparse/dense, shared tables, varying shapes) round-trip exactly under the chosen precision policy.

## Current Conventions (provisional)

- Place 0 = integer units (10^0)
- Place k > 0 = 10^{-k} (leading zeros in the key encode the place)
- Two-digit integers emit the structural marker table `"11"` plus tens (place 0) and units (key `uN`, internal place -2)
- Pure zero currently produces no occurrence entries
- Sign is carried on the highest-place non-zero digit (or on the units key for forced two-digit negatives)

These conventions are expected to change once the open issues above are closed.

## Next required work

1. Freeze the canonical representation and precision policy.
2. Make integer width / decimal placement explicit metadata rather than inferred.
3. Define the binary encoding of the 11 marker.
4. Expand the test suite to randomized arrays and prove exact round-trip.
5. Only then implement Path B (direct table computation) and storage accounting.
