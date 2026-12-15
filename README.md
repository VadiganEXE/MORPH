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
    residual_degree=3,           # independent second search over the residual
    residual_moduli=(2, 3, 5),
    residual_max_equations=100,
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

After the primary pass, MORPH starts a **fresh second search** over the
remaining residual. By default this second pass uses degree `degree + 1`;
`residual_degree`, `residual_moduli`, and `residual_max_equations` configure
it independently. The two passes can therefore discover different equation
families. Their polynomial bases are combined into one runtime moment basis,
so mixed-degree equations execute together.

The final unexplained values are stored as sparse coordinate/value pairs when
sparse; otherwise MORPH keeps a dense residual rather than paying excessive
index storage. The forward path evaluates equations by grouped input moments and
adds the residual; it does not materialize the original weight tensor.

## First measured equation-cover result

The CI benchmark uses a deliberately constructed FP32 parity-pattern cube with
shape `[2048, 32, 64]`. Two modular equations cover every entry and the sparse
residual is empty. The measured report was:

- Original storage: 16 MiB; represented storage: 65,672 bytes (**255.5x**).
- Estimated multiply-accumulate count: 4,194,304 dense vs 6,144 equation-path
  operations (**682.7x** fewer by this simplified count).
- Across CI runs, CPU batch-1 speedup varied from **1.29x to 3.90x** (median about **1.61x**); these noisy runner timings are not a stable performance claim.
- Exact weight reconstruction passed; relative output error was
  between `4.62e-7` and `2.75e-6` across runs.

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
