# Full-matrix tiled equation + residual result

**Run:** [GitHub Actions 49683869559](https://github.com/VadiganEXE/MORPH/actions/runs/49683869559)

This run tested every 64×64 tile in ten complete Kimi K3.1 expert matrices. It did not extrapolate from a handful of sample tiles.

## Method

For each tile, compare these bases:

- No equation base (the tile is represented entirely by its residual).
- Coordinate polynomial surfaces of degree 1 through 5:
  \\(W_{ij} \approx \sum_{p+q\le d} c_{pq}x_j^p y_i^q\\)

The residual is encoded using the native MXFP4 E2M1 codebook, with one E8M0 scale per 32 residual values. The residual code stream and scale stream are independently compressed with zlib level 9 only when the compressed stream is smaller. Polynomial coefficients are stored as FP16. The tile header allowance is 24 bytes.

For each tile, choose the smallest candidate satisfying both:
- Relative Frobenius reconstruction error ≤ 5%.
- Relative output error ≤ 5% on a batch of 32 seeded Gaussian activation vectors.

The column tile boundaries align to the native MXFP4 group boundaries.

## Results

| Metric | Result |
|---|---:|
| Complete matrices | 10 |
| Matrix dimensions | 3,072 × 3,584 each |
| Tiles tested | 26,880 |
| Tiles meeting both 5% error limits | 26,880 / 26,880 |
| Native MXFP4 size | 58,490,880 bytes |
| Encoded size | 53,902,862 bytes |
| Bytes saved | 4,588,018 bytes |
| Storage ratio vs native MXFP4 | 1.0851× |
| Relative storage reduction | 7.84% |
| Mean relative weight error | 3.338% |
| Mean relative activation-output error | 3.317% |

### Selected tile representations

| Representation | Tiles |
|---|---:|
| Degree-1 coordinate polynomial + E2M1 residual | 18,390 |
| Degree-2 coordinate polynomial + E2M1 residual | 3,139 |
| Degree-3 coordinate polynomial + E2M1 residual | 236 |
| Degree-4 coordinate polynomial + E2M1 residual | 2 |
| E2M1 residual only | 5,113 |

## Interpretation and limits

This is a measured compression result on all tiles of the ten selected matrices, not just a sample. It clears the 95% relative reconstruction target and beats native MXFP4 by 7.84%.

It is **not** a 10× or 100× compression result. The residual is still a dense E2M1 matrix for every tile; the polynomial base mainly makes the residual symbol stream more compressible. Therefore this result does not yet eliminate dense residual matrix multiplication or establish an inference speedup.

The activation test uses synthetic Gaussian vectors, not activations captured from a running Kimi model. It also does not establish end-to-end perplexity or task-quality preservation. Those are separate validation gates.

## Next experiments

1. Compare 128×128 tiles against 64×64 tiles on the same source matrices.
2. Expand the equation search with piecewise polynomial bases, polynomially encoded low-rank factors, and mixed residual sequences.
3. Reduce residual density/precision without exceeding the 5% error bound; reject any candidate that only saves storage by silently violating accuracy.
4. Measure direct operator latency separately from serialized size.
