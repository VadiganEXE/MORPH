# MORPH

**Greedy equation discovery and direct execution for neural-network weight tensors.**

MORPH searches a weight matrix or 3-D weight cube for compact equations that
generate scattered entries. Each equation has:

- a modular coordinate predicate selecting a non-contiguous support set;
- a multivariate polynomial generating the values at those coordinates;
- a direct contraction path that applies the equation to an input without
  reconstructing the dense weight tensor.

The algorithm repeatedly fits equations to the current residual, accepts only
equations that eliminate exact source-dtype residual values, subtracts their
contribution, and leaves every unexplained value in a sparse residual.

## Evolutionary symbolic equation inventor

A separate experimental engine now lives in `morph.inventor`. Unlike the
existing modular-polynomial cover, it evolves expression trees built from
coordinate variables, fitted constants, arithmetic, trigonometric functions,
nonlinearities, and nested compositions. Candidate constants are optimized
numerically; structures are mutated across generations.

Example:

```python
from morph import invent_equations

report = invent_equations(
    weight_matrix,
    max_equations=8,
    population_size=40,
    generations=4,
    optimization_steps=70,
)
for equation in report.equations:
    print(equation.expression, equation.validation_r2)
print("equation bytes:", report.equation_bytes)
print("raw residual bytes:", report.residual_bytes)
print("zlib residual bytes:", report.residual_compressed_bytes)
print("zlib original bytes:", report.original_compressed_bytes)
print("zlib represented bytes:", report.represented_compressed_bytes)
print("storage ratio vs zlib:", report.storage_ratio_vs_zlib)
```

The fit uses a deterministic held-out coordinate split. Equations are accepted
only when they improve held-out residual error. Remaining residuals are retained
in the original source dtype; no quantization or sparse-residual shortcut is
used. The report includes both raw residual bytes and exact zlib-compressed
residual bytes, plus the zlib-compressed original baseline. Equation ASTs and
constants have explicit binary byte accounting. Consequently this first
inventor is intentionally conservative and will not claim compression when
the residual remains dense. It currently supports
2-D matrices and is an evolutionary search baseline, not yet a universal
equation-discovery solution.

## First symbolic-invention storage win (synthetic)

The CI test generates a previously unseen two-coordinate sinusoid in a
32×40 FP32 matrix and asks the inventor to rediscover it. The current run
discovered an equivalent expression after evaluating 76 candidates:

- Held-out relative residual error: 8.93e-8.
- Binary equation encoding: 66 bytes.
- Losslessly zlib-compressed residual: 899 bytes.
- Original zlib-compressed matrix: 4,706 bytes.
- Complete equation + compressed residual: 965 bytes.
- Storage ratio against zlib baseline: **4.88×**.
- Search time: approximately 5.2 seconds on the GitHub CPU runner.

This is an actual storage win with no quantization: the residual is preserved
losslessly in the original FP32 dtype and compressed with zlib. The source is
deliberately generated from a compact equation, so this proves the inventor can
rediscover a planted equation and exploit its residual structure. It does not
establish that real pretrained weights contain comparable structure. That is
the next benchmark.

## First real Kimi tile result

The first real-weight run tested rows 0:128 and columns 0:128 of
`language_model.model.layers.1.block_sparse_moe.experts.0.w1` from
`AlephFunk/Kimi-K3.1-Pro-expert-slices-0-15`. The source is native MXFP4
E2M1 + E8M0 group-32 scales, decoded to FP16 for the equation fit.

- Candidate attempts: 512.
- Accepted equations: **0**.
- Original decoded-FP16 zlib bytes: 10,892.
- Residual zlib bytes: 10,892.
- Equation framing overhead: 4 bytes.
- Total equation + residual: 10,896 bytes.
- Native MXFP4 tile zlib bytes: 7,993.
- Search time: 18.84 seconds.

This tile did not contain a held-out coordinate equation under the current
grammar and acceptance threshold. MORPH did not compress it: the representation
was effectively the original decoded residual, and it was larger than native
MXFP4. This is a measured negative result for one 128×128 tile, not proof that
other regions, projections, or richer feature grammars have no exploitable
structure.

## SVD + equation + masked sparse correction

MORPH now has an experimental hybrid representation:

`W_hat = U_k diag(s_k) Vh_k + f(i,j) + S`

1. Truncated SVD captures broad correlated structure.
2. Symbolic regression searches for a compact equation over the post-SVD residual.
3. A sparse correction mask stores additive deltas only at selected flat indices.
4. The mask is selected by a global Frobenius-error budget relative to the
   original matrix, not relative to the residual. This prevents a large
   residual from silently exceeding the requested whole-matrix error.
5. The decoder evaluates the SVD factors and equations, then applies the
   sparse corrections at their exact positions.

If an equation predicts 7 where the true post-SVD value is 2, the sparse entry
stores -5 at that coordinate. It does not store a second competing value or
allow the incorrect prediction to leak into the reconstruction.

API: `fit_svd_equation_sparse(weight, rank=..., max_relative_error=...)`.
The report exposes the SVD factors, equation records, sparse indices/deltas,
actual reconstruction, and byte counts. `report.decode()` reconstructs from
those stored components.

This is related to low-rank-plus-sparse decomposition and outlier-aware
compression, but it is not identical to Robust PCA, SpQR, or SqueezeLLM:
MORPH's distinguishing component is the symbolic equation approximation
between the low-rank base and sparse exact-position corrections. Those methods
use different objectives and/or quantization schemes.

The hybrid representation is experimental. Compression must be judged by
serialized payload bytes and reconstruction error on real weight matrices;
SVD factors and sparse indices can cost more than the original tensor when
the matrix has no exploitable structure.

### First hybrid stress-test result

A synthetic 24×32 matrix containing a rank-1 component, a sinusoidal component,
and three deliberately corrupted coordinates was reconstructed using rank-1
SVD, two discovered equations, and sparse corrections.

At a 1% relative Frobenius error budget:
- Two equations discovered from 152 candidate evaluations.
- 453 sparse coordinate corrections.
- Equation encoding: 144 bytes.
- SVD factors: 228 bytes.
- Sparse indices + values: 2,718 bytes (uint16 indices + FP32 deltas).
- Complete payload after zlib: 2,852 bytes.
- Original FP32 matrix after zlib: 2,890 bytes.
- Relative reconstruction error: 0.996%.
- Storage ratio against zlib baseline: **1.013×** (1.3% smaller).

At a 5% relative Frobenius error budget on the same synthetic matrix:
- Two equations and 52 sparse corrections.
- Complete payload after zlib: 707 bytes.
- Original FP32 matrix after zlib: 2,890 bytes.
- Relative reconstruction error: 4.984%.
- Storage ratio against zlib baseline: **4.09× smaller**.

This demonstrates the intended tradeoff: a looser error budget allows the
equation to cover more positions and the mask to correct only the largest
mistakes. At 1%, corrections dominate; at 5%, the same representation wins
substantially. This remains a planted synthetic pattern, not a pretrained
weight result.

Both settings pass reconstruction and decoder checks. At 1% error the win is
only 1.3%; at 5% error the representation is 4.09× smaller. This confirms that
the error budget and sparse correction count dominate the storage tradeoff. The
next optimization must jointly choose SVD rank, equation coverage, and
correction count by final serialized bytes—not optimize equation fit in isolation.

### First real Kimi tile result

The hybrid benchmark ran on rows 0:128 and columns 0:128 of expert 0,
layer 1, projection `w1` from the Kimi K3.1 expert bundle. Source weights
were MXFP4 E2M1 with E8M0 group-32 scales, decoded to FP16 for fitting.
The run used SVD rank 8 and a 5% relative Frobenius error budget.

- Equations discovered: **0** from 96 candidate evaluations.
- Sparse corrections: 13,360 of 16,384 positions.
- SVD factors: 8,224 bytes.
- Sparse indices + values: 53,440 bytes.
- Complete compressed hybrid payload: 47,524 bytes.
- Decoded FP16 zlib baseline: 10,892 bytes.
- Native MXFP4 + scales zlib baseline: 7,993 bytes.
- Relative reconstruction error: 4.998%.
- Hybrid/native-MXFP4 storage ratio: **0.168×** (about 5.95× larger).

The binary decoder matched the encoder-side reconstruction. However, the real
tile is a clear compression failure: the equation grammar found no useful
pattern and the sparse correction mask became almost dense. This is why the
synthetic 4.09× result must not be generalized to trained weights. The next
work needs better candidate features or a different representation of the
post-SVD residual, while retaining exact byte-cost accounting.

## Tolerance-window mask + absolute overrides

A second decoder experiment is available as `morph.masked.fit_masked_svd_equation`.
It implements the bulk-mask form:

```
base = truncated_SVD(W) + equation(post_SVD_residual)
W_hat = base * (1 - override_mask) + override_values
```

The mask is bit-packed (one bit per matrix position). At masked positions,
the payload stores the **original weight**, not a delta. The decoder therefore
suppresses a bad equation prediction completely before inserting the exact
replacement. This is the unambiguous override behavior: an equation prediction
of 7 cannot leak into a position whose original value is 2.

The implementation chooses the largest tolerance threshold `epsilon` whose
uncorrected errors stay within the requested whole-matrix relative Frobenius
budget. `hit_rate` is the fraction of positions that need no override.
It is a storage diagnostic, not a claim that model quality is unchanged.
The serialized payload includes the FP32 SVD factors, equation records,
packed mask, and source-dtype absolute override values. `decode()` reads the
serialized payload and reconstructs the matrix independently.

Example:

```python
from morph import fit_masked_svd_equation

report = fit_masked_svd_equation(
    weight_matrix,
    rank=8,
    max_relative_error=0.01,
)
print("equation hit rate:", report.hit_rate)
print("overrides:", report.override_count)
print("epsilon:", report.epsilon)
print("compressed bytes:", report.compressed_payload_bytes)
print("zlib baseline:", report.original_compressed_bytes)
print("ratio:", report.compression_ratio)
assert report.decode().shape == weight_matrix.shape
```

The hit-rate claim must be read alongside the epsilon and reconstruction
error. A high hit rate at a large epsilon can hide unacceptable perturbations.
For neural-network use, the next validation stage is layer-output error and
task-level evaluation on the actual model, not just weight-space error.

## Core API

```python
import torch
from morph import fit_equation_cover

# Weight cube: [output_features, input_y, input_z]
weight = torch.randn(128, 32, 64, dtype=torch.float16)

operator, report = fit_equation_cover(
    weight,
    degree=2,
    moduli=(2, 3, 5),
    max_equations=100,
    target_residual_fraction=0.05,
)

# x: [batch, input_y * input_z]
y = operator(x)

print(report)
```

Matrices [out, in] are supported as well. For MoE experts, each gate/up/down
projection can be represented independently and packaged with
`build_expert_from_dense`.

## Algorithm

For each candidate modulus (p), MORPH searches modular hyperplanes:

[
(a_0 i_0 + a_1 i_1 + \cdots) \bmod p = r
]

On each selected support, it fits a low-degree polynomial in normalized
coordinates. The equation is evaluated in the source dtype and accepted only
when it exactly removes at least one residual value. The greedy loop selects
the equation with the highest exact-value removal per stored coefficient.

The remaining values are stored as sparse coordinate/value pairs when sparse;
otherwise MORPH keeps a dense residual rather than paying excessive index
storage. The forward path evaluates equations by grouped input moments and adds
the residual;
it does not materialize the original weight tensor.

## First measured equation-cover result

The CI benchmark uses a deliberately constructed FP32 parity-pattern cube with
shape `[2048, 32, 64]`. Two modular equations cover every entry and the sparse
residual is empty. The measured report was:

- Original storage: 16 MiB; represented storage: 65,672 bytes (**255.5x**).
- Estimated multiply-accumulate count: 4,194,304 dense vs 6,144 equation-path
  operations (**682.7x** fewer by this simplified count).
- CPU batch-1 latency: 0.786 ms dense vs 0.201 ms equation path (**3.90x**).
- Exact weight reconstruction passed; relative output error was
  `2.75e-6`.

This is a synthetic structure designed to match the current equation family.
It does not establish the same compression or speedup on pretrained model
weights. The arithmetic-count estimate is not a substitute for measured
latency, and the current engine still needs broader equation families and
real-checkpoint validation.

## Important limitations

- This is a concrete first equation family, not a universal symbolic-regression
  solver. It currently searches modular hyperplane supports and low-degree
  polynomials.
- Exact source-weight reconstruction is preserved by retaining unexplained
  values. A 95% coverage target is not guaranteed; the report exposes the
  measured residual fraction.
- Equation count alone is not a compression metric. Compare equation
  coefficients, support metadata, sparse indices/values, and serialized bytes.
- A compact equation is not automatically faster. The grouped-moment forward
  path must be benchmarked against dense GEMM at the target shape, dtype, device,
  and batch size before claiming compute savings.
- Reconstructing a weight tensor is available only through the validation
  method `dense_weight()`; normal inference does not call it.

## Install and test

```bash
python -m pip install -e ".[test]"
pytest -q
```

Requires Python 3.10+ and PyTorch 2.1+.
