# MORPH

**Mathematical weight representations and direct execution for neural networks.**

MORPH investigates whether pretrained weight tensors can be represented by compact mathematical structures and evaluated directly, without reconstructing dense weights at inference time.

The target is not merely fewer stored parameters. The target is lower measured execution cost while preserving block outputs and end-to-end model quality.

## Expert-granular MoE path

`morph.moe.SwiGLUExpert` packages gate, up, and down projection operators as one logical expert and evaluates `down(silu(gate(x)) * up(x))` directly. The router remains external and continues selecting expert IDs; only selected expert modules should be invoked. `build_expert_from_dense` accepts a projection-builder callback so each projection can use an equation-plus-residual representation without reconstructing its dense matrix. Qwen4-35B-A3B defaults are recorded in `QWEN4_35B_A3B`: 40 layers, 256 routed experts/layer, top-8, hidden 2048, intermediate 512. This API packages operators; it does not claim that the current equation methods compress real Qwen4 expert weights. The next acceptance gate is a real SafeTensors expert extraction, per-projection fit, output comparison, and complete activated-expert latency/storage benchmark.

## Current research candidates

- **Kronecker sums:** SVD of a rearranged matrix; direct factorized linear execution.
- **2-D equation tables:** a combined coordinate equation `W = Phi_out @ C @ Phi_in.T`, using Chebyshev coordinate bases. Forward contracts through the basis and coefficient matrix without constructing `W`.
- **3-D equation cubes:** a hierarchical representation with 8 corners, 12 one-dimensional edge equations, 6 face-interior interaction groups, and a volume-interior interaction. The first axis is output; the other two axes form the input plane. Forward contracts the input plane directly through stored basis coefficients without materializing the dense cube.
- **Monarch:** `M = P L P^T R`, with two block-diagonal factors and a perfect-shuffle permutation. Dense-to-Monarch projection uses the analytical per-block rank-1 SVD solution from Dao et al. (2022).
- **Butterfly:** a product of `log2(n)` stages of pairwise 2x2 mixes. Dense-to-butterfly projection currently uses Adam fitting and is therefore iterative/nonconvex.

The coordinate, Monarch, and butterfly methods are research candidates, not claims that arbitrary neural-network weights are compressible. Random dense controls are included because structured synthetic examples alone would be misleading. The 3-D cube fitter uses separable per-axis projections rather than a full tensor-product design matrix; validation reconstruction materializes only the output cube.

## Install and test

```bash
python -m pip install -e ".[test]"
pytest -q
```

Requires Python 3.10+ and PyTorch 2.1+.

## Benchmarks

Coordinate candidates:

```bash
PYTHONPATH=src python benchmarks/coordinate_synthetic.py --repeats 100

3-D equation block-size / polynomial-degree / sparse-residual sweep:

```bash
PYTHONPATH=src python benchmarks/cube_sweep.py --sizes 16 24 32 48 64 96 --degrees 1 2 3 4 6 8 --kinds smooth mixed random --batch 4
PYTHONPATH=src python benchmarks/cube_sweep.py --device cuda --sizes 32 64 96 128 --degrees 1 2 3 4 6 8
```

See [measured 3-D cube sweep results](docs/cube_sweep_results.md) for the CPU block-size, accuracy, and sparse-residual findings.
```

Monarch, butterfly, Kronecker, and dense execution:

```bash
PYTHONPATH=src python benchmarks/structured_benchmark.py --sizes 16 64 256 --batch 1 --repeats 100
PYTHONPATH=src python benchmarks/structured_benchmark.py --device cuda --sizes 256 1024 --batch 1
```

The benchmark reports decomposition time separately from direct inference latency, relative output error, and parameter ratio. See [structured experiment results](docs/structured_results.md) for the first measured Monarch/Butterfly CPU comparison and limitations. CPU microbenchmarks are diagnostic only; they do not establish GPU speedups or pretrained-model results. Monarch currently requires square widths `n=m^2`; butterfly currently requires power-of-two square widths. Rectangular transformer projections and padding policies remain unimplemented.


Transformer-shaped stress test (ten approximately 100 MB blocks, six 2048x2048 matrices per block, batch-1 inference, multiple weight distributions):

```bash
PYTHONPATH=src python benchmarks/transformer_weight_suite.py --blocks 10 --matrices-per-block 6 --degrees 2 4 --batch 1 --repeats 8 --threads 1 --report morph-1gb-stress.json
```

This suite generates about 1.006 GB of FP32 test weights across ten distinct synthetic distributions and evaluates each matrix as a real 2048x2048 linear projection reshaped to the equation engine's [2048, 32, 64] input/output axes. It includes Gaussian, truncated Gaussian, heavy-tailed, outlier-mixture, low-rank-plus-noise, separable-polynomial, noisy separable, axis-correlated, block-structured, and sparse-mixture controls. These are synthetic stress controls, not downloaded Qwen weights. The CI workflow uploads the JSON report as `morph-1gb-stress-results`. Real SafeTensors validation remains the next acceptance gate.

## Important distinctions

- Exact recovery of a deliberately structured synthetic tensor proves implementation correctness for that structure, not compressibility of arbitrary model weights.
- A smaller representation does not guarantee faster execution. Tensor contractions, kernel launch overhead, and memory traffic can erase arithmetic savings.
- Decomposition cost is measured separately from inference cost.
- Dense materialization methods are validation/export utilities only, never part of the direct forward path.
- Dense fallback remains necessary when a candidate fails its error or cost constraints.
- The current Monarch and butterfly forward paths are unfused PyTorch implementations. A fused CUDA/Triton kernel is required before drawing GPU performance conclusions.

## Research target

The long-term acceptance target is at least 20x less measured computation for eligible blocks, with explicit output-error limits and end-to-end validation on a real pretrained model. No such pretrained-model result is claimed by this research baseline.

## License

Apache-2.0.
