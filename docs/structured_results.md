# Structured operator experiment results

Date: 2026-12-14

## Test environment

- Python 3.13.5
- PyTorch 2.10.0+cpu
- CPU only; CUDA unavailable
- OMP_NUM_THREADS=1, MKL_NUM_THREADS=1
- 10 warm-up calls and 100 timed calls per operator
- Batch sizes 1 and 32
- Random Gaussian square weights; all methods compared against torch.nn.functional.linear

These are local CPU microbenchmarks, not GPU or language-model results.

## Direct execution at width 256

| Batch | Dense (ms) | Kronecker rank-4 (ms) | Monarch (ms) | Butterfly (ms) |
|---:|---:|---:|---:|---:|
| 1 | 0.00876 | 0.18815 | 0.03698 | 0.21734 |
| 32 | 0.03931 | 0.23606 | 0.22192 | 0.79214 |

At batch 1, Monarch was about 4.2x slower than dense, Butterfly about 24.8x slower, and the rank-4 Kronecker baseline about 21.5x slower. At batch 32, Monarch was about 5.6x slower, Butterfly about 20.2x slower, and Kronecker about 6.0x slower.

## Random-weight reconstruction quality at width 256

| Method | Parameter reduction | Relative output error, batch 1 |
|---|---:|---:|
| Kronecker rank-4 | 32x | 0.945 |
| Monarch | 8x | 0.931 |
| Butterfly | 16x | 0.952 |

The errors are far too large for direct substitution into a pretrained model. These are not successful model-compression results.

## Positive controls

- Monarch's analytical rank-1-per-block SVD projection recovered generated Monarch matrices with relative Frobenius error below 1e-12 in float64.
- Butterfly fitting recovered a generated width-8 butterfly matrix to about 0.24% relative Frobenius error after 1,000 Adam steps in the tested seed. This is an optimization-based fit, not an analytical projection.
- The structured operator tests cover float32/float64, leading dimensions, bias, several widths, shape rejection, direct-vs-materialized equivalence, and structured positive controls. Local result: 20 tests passed.

## Conclusion

Neither direct PyTorch implementation meets the 10x speedup target. The current operators are unfused and pay for multiple tensor operations, permutations, and small matrix kernels. Monarch is the more promising of the two: its projection is analytical and its direct path is substantially cheaper than Butterfly's, but it still loses to dense execution in these CPU tests. Butterfly has the better asymptotic arithmetic count but the worst measured latency here.

Do not use either method to replace pretrained transformer matrices yet. The next required work is (1) correct rectangular/padded support for real projection shapes, (2) fused Triton/CUDA kernels, (3) activation-weighted projection, and (4) held-out layer-output and end-to-end perplexity evaluation. CUDA was unavailable in this test environment, so no GPU speed claim is made.
