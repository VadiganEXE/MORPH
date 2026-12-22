# MORPH Phase 1 — Python Positional Compute Engine

Clean restart for Phase 1 of the positional table representation.

## What is committed on `main`

```
morph/
  __init__.py
  tables.py          # TableId, Table, MorphTableCollection, ...
  encoder.py         # encode_value / encode_tensor (+ explicit integer-width path)
  reconstruction.py  # Path A full reconstruction
docs/
  DESIGN.md          # conventions + open issues that must be closed first
tests/
  test_two_digit_marker.py
README.md
```

The required hand-picked tests (`5`, `05`, `15`, `17`, `20`, `10`, `-3`, `-15`) currently pass under the provisional conventions documented in `docs/DESIGN.md`.

## Important design issues still open

See `docs/DESIGN.md` for details. In short:

- Numerically `05 == 5`. Integer width cannot be inferred from a Python float; it must be explicit metadata.
- The `11` marker must be a distinct two-bit / structural symbol, not confusable with ordinary digit-1 occurrences.
- Canonical representation, precision/rounding policy, sign, and pure-zero handling must be frozen.
- Randomized tensor round-trips are required before Path B (direct table computation) or storage claims.

## Status of the old tree

Previous top-level Python codecs/packers were removed. The large `llama.cpp/` subtree and a few other directories remain (full recursive wipe via API is impractical). They can be pruned with a local force-push of a clean history if desired.

## Next required steps

1. Freeze the canonical digit representation and precision policy.
2. Make integer width / decimal placement explicit.
3. Define the binary encoding of the marker.
4. Prove exact round-trip on randomized tensors.
5. Only then implement Path B and storage/performance accounting.
