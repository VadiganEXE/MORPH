# MORPH handoff status

Last repository inspection: 2026-12-16.

## Repository state

- Repository: https://github.com/VadiganEXE/MORPH
- Latest observed commit: `b7d3f18593c370f243168e9c67f64cc3bfa7e873`
- Latest commit message: `Document residual-error equation scoring`
- Latest observed development branch: `morph/equation-vector-validation`
- The latest commit is present in GitHub. Do not assume the older equation-cover benchmark branch and the latest default-branch implementation are identical; inspect the target branch before changing code.

## Current implementation direction

The recent implementation changes equation candidate selection from exact-value removal to reduction in residual squared error:

- For each candidate, compute the squared residual error before and after its prediction on the candidate support.
- Score by positive finite error reduction.
- Keep approximation error in the residual; it must not be silently discarded.
- The greedy stage accepts a contribution only when total residual energy decreases.
- The second residual pass is expected to reduce residual energy, not necessarily eliminate it.
- The test was changed accordingly: it asserts nonzero remaining residual, lower residual norm, and reconstruction equivalence.

Relevant recent commits:
- `aaf2b4701644e8259ca5f1e52852b45d6b8254a7` — Score equations by residual error reduction.
- `d7e840b434b18349c112195677ef15f63885594e` — Assert second pass reduces residual energy.
- `b7d3f18593c370f243168e9c67f64cc3bfa7e873` — Document residual-error equation scoring.

## CI status — currently failing

Latest observed push workflow:
https://github.com/VadiganEXE/MORPH/actions/runs/49650374765

- Workflow: `equation-cover`
- Run: `148`
- Result: **failure**
- Test summary: **2 failed, 8 passed**
- Benchmark step was skipped because pytest failed.

Failing tests:
1. `tests/test_equations.py::test_unexplained_random_matrix_values_remain_in_sparse_residual`
2. `tests/test_equations.py::test_residual_gets_an_independent_higher_degree_equation_pass`

Both failures occur at `torch.equal(operator.dense_weight(), weight)`. Printed tensors appear visually identical, but exact equality returns false. Investigate numerical reconstruction/rounding and source-dtype semantics; do not weaken exactness assertions without defining the intended contract. The run log also reports a non-fatal PyTorch warning that NumPy is unavailable in that environment.

## Previous real-checkpoint benchmark — historical result, not current CI

A separate OLMoE real-weight experiment completed successfully:
https://github.com/VadiganEXE/MORPH/actions/runs/49932219766

It tested one Layer 0 expert `gate_proj` tensor (1024 x 2048) and a 64-expert cross-expert mean/delta representation. At a 0.95% relative-error ceiling:

- Zero-spike: 2,716,172 bytes; 15.2265% smaller than native Zstd and 3.5390% smaller than byte-shuffled Zstd.
- SVD row basis k=4/8/16/32: all larger than the shuffled baseline.
- Cross-expert arithmetic mean plus deltas across 64 experts: 225,326,026 bytes versus 181,939,419-byte shuffled baseline; it was larger.
- These are tensor-level reconstruction/activation measurements, not end-to-end perplexity or model-quality results.
- None of those methods achieved 95–99% compression.

The experiment script and workflow from that run were on the historical branch `morph/equation-vector-validation`; verify their current availability before relying on them.

## Handoff priorities

1. Fix the two exact-reconstruction test failures while preserving residual correctness.
2. Re-run the complete test suite and confirm the benchmark step executes.
3. Verify which branch contains the intended active implementation before further experiments.
4. Keep synthetic equation-cover results separate from real pretrained-weight measurements.
5. Report complete serialized bytes (equations, metadata, indices, residuals, headers), not equation payload alone.
6. Do not claim a compression ratio or speedup without a real checkpoint, decoded-output validation, and measured runtime.
