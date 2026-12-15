# MORPH

**Mathematical weight representations and direct execution for neural networks.**

MORPH investigates whether pretrained weight tensors can be represented by compact mathematical structures and evaluated directly, without reconstructing dense weights at inference time.

The target is not merely fewer stored parameters. The target is lower measured execution cost while preserving block outputs and end-to-end model quality.

## Status

This repository starts with an executable Kronecker-sum research baseline. It is not evidence of a 20× reduction on pretrained models. Random dense matrices generally do not contain exploitable structure; MORPH must measure each candidate and retain a dense fallback.

## Current implementation

- Kronecker-sum decomposition using an SVD of a rearranged matrix.
- Direct factorized linear execution; dense weights are not reconstructed in the forward path.
- Relative Frobenius reconstruction error reporting.
- Dense fallback when dimensions or quality constraints make the representation unsuitable.
- Tests for exact structured recovery, output equivalence, and fallback behavior.

## Install

```bash
python -m pip install -e ".[test]"
pytest -q
```

Requires Python 3.10+ and PyTorch 2.1+.

## Quick start

```python
import torch
from morph import decompose_kronecker

# W has shape [out_features, in_features].
W = torch.randn(64, 64)
layer, report = decompose_kronecker(
    W,
    out_factors=(8, 8),
    in_factors=(8, 8),
    max_relative_error=1e-5,
)

x = torch.randn(4, 64)
y = layer(x)
reference = torch.nn.functional.linear(x, W)

print(report)
print("max output error:", (y - reference).abs().max().item())
```

## Important distinction

A smaller factor representation does not automatically mean faster execution. Tensor contractions, kernel launch overhead, and memory traffic can erase arithmetic savings. Benchmark the complete target workload on the target device. Do not report estimated MAC reduction as measured latency speedup.

## Research target

The long-term acceptance target is at least 20× less measured computation for eligible blocks, with explicit output-error limits and end-to-end validation on a real pretrained model. No such pretrained-model result is claimed by this initial baseline.

## License

Apache-2.0.
