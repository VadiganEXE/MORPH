# MORPH Phase 1 — Python Positional Compute Engine

Clean restart of the repository for Phase 1 of the positional table representation.

See the local development tree and `docs/DESIGN.md` for the explicit data structures, two-digit marker rules, reconstruction equations, and test plan.

## Status

- Previous top-level Python codecs / packers removed.
- Large `llama.cpp` subtree still present (full recursive wipe via API is not practical; can be pruned manually or via force-push of a clean history if desired).
- New Phase 1 implementation lives under a clean modular layout (tables, encoder, reconstruction, tests).

## Required tests (passing)

`5`, `05`, `15`, `17`, `20`, `10`, `-3`, `-15`

Reconstruction matches the original values exactly for the supported representation.
