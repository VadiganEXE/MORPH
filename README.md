# MORPH

**Mathematical weight representations and direct execution for neural networks.**

MORPH investigates whether pretrained weight tensors can be represented by compact mathematical structures and evaluated directly, without reconstructing dense weights at inference time.

The target is not merely fewer stored parameters. The target is lower measured execution cost while preserving block outputs and end-to-end model quality.

## Current research candidates

- **Kronecker sums:** SVD of a rearranged matrix; direct factorized linear execution.
- **2-D equation tables:** a combined coordinate equation `W = Phi_out @ C @ Phi_in.T`, using Chebyshev coordinate bases. Forward contracts through the basis and coefficient matrix without constructing `W`.
- **3-D equation cubes:** a hierarchical representation with 8 corners, 12 one-dimensional edge equations, 6 face-interior interaction groups, and a volume-interior interaction. The first axis is output; the other two axes form the input plane. Forward contracts the input plane directly through stored basis coefficients without materializing the dense cube.

These coordinate methods are initial mathematical candidates, not claims that arbitrary neural-network weights are compressible. Random dense controls are included because smooth synthetic examples alone would be misleading.

## Install and test

```bash
python -m pip install -e ".[test]"
pytest -q
```

Requires Python 3.10+ and PyTorch 2.1+.

## Synthetic benchmark

```bash
PYTHONPATH=src python benchmarks/coordinate_synthetic.py --repeats 100
```

This compares structured synthetic tensors with random controls and reports representation size, reconstruction/output error, and CPU timing. CPU microbenchmarks are diagnostic only; they do not establish GPU speedups or pretrained-model results.

## Important distinctions

- Exact recovery of a deliberately structured synthetic tensor proves implementation correctness for that structure, not compressibility of arbitrary model weights.
- A smaller representation does not guarantee faster execution. Tensor contractions, kernel launch overhead, and memory traffic can erase arithmetic savings.
- Decomposition cost is measured separately from inference cost.
- Dense materialization methods are validation/export utilities only, never part of the direct forward path.
- Dense fallback remains necessary when a candidate fails its error or cost constraints.

## Research target

The long-term acceptance target is at least 20× less measured computation for eligible blocks, with explicit output-error limits and end-to-end validation on a real pretrained model. No such pretrained-model result is claimed by this research baseline.

## License

Apache-2.0.
