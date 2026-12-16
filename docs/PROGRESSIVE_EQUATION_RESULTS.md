# Progressive equation experiments on real Kimi K3.1 weights

These are measured results from ten real 256×256 tiles extracted from the
original MXFP4 expert-index-0 bundle. They are tiles from full matrices, not
full expert matrices. Source projections cover layers 1, 10, 11, and 12.

The 5%, 10%, 20%, 50%, 70%, 85%, and 95% checkpoints are recorded from
incremental equation expansions. Both relative weight error and activation
output error are measured. The output test uses random activation batches.
The source tile is about 34,816 bytes in native MXFP4 plus scales and 131,072
bytes in FP16.

## Modular polynomial equations

The existing modular-hyperplane polynomial fitter selected **zero equations**
on all ten Kimi tiles. It left the residual dense and achieved no compression.
This candidate family does not describe these weight tiles.

## Rank-one separable equations

Each equation is a rank-one term derived from one singular component. At each
residual budget, components are added until both weight and activation-output
error are at most 5%.

| Equation capture | Mean equations | Mean encoded size | Mean weight error | Mean output error | Size vs native MXFP4 |
|---:|---:|---:|---:|---:|---:|
| 5% | 1.0 | 252.2 KiB | 0.34% | 0.34% | 0.135× |
| 10% | 1.0 | 239.4 KiB | 1.49% | 1.49% | 0.142× |
| 20% | 34.9 | 247.7 KiB | 4.95% | 4.95% | 0.137× |
| 50% | 166.6 | 302.6 KiB | 4.92% | 4.93% | 0.112× |
| 70% | 193.9 | 278.7 KiB | 4.91% | 4.91% | 0.122× |
| 85% | 206.8 | 253.2 KiB | 4.93% | 4.93% | 0.134× |
| 95% | 214.6 | 235.4 KiB | 4.87% | 4.90% | 0.144× |

The error target is met, but the encoding is roughly 7–9× larger than native
MXFP4. It is not a compression solution.

## Kronecker-product equations

The matrix is rearranged and decomposed into terms of the form
\(A_k \otimes B_k\). The direct activation evaluator was checked against
dense projection. The ten-tile results were effectively the same as rank-one
SVD: 1–215 equations depending on the checkpoint, about 235–303 KiB encoded,
and 0.11–0.14× the native MXFP4 size. This family did not improve storage.

## 2-D DCT cosine equations

Each equation is a separable cosine term
\(c_{kl}Q_{ki}Q_{lj}\), with a generated orthonormal DCT basis. The top
coefficients are added incrementally; up to 5% of coefficient residuals are
retained exactly.

| Equation coverage | Mean weight error | Mean output error | Mean encoded size | Size vs native MXFP4 | Tiles meeting 5% |
|---:|---:|---:|---:|---:|---:|
| 5% | 74.87% | 74.60% | 35.2 KiB | 0.965× | 0/10 |
| 10% | 66.50% | 66.36% | 41.6 KiB | 0.817× | 0/10 |
| 20% | 52.56% | 52.50% | 54.4 KiB | 0.625× | 0/10 |
| 50% | 22.59% | 22.69% | 92.8 KiB | 0.366× | 0/10 |
| 70% | 9.12% | 9.07% | 118.4 KiB | 0.287× | 0/10 |
| 85% | 2.29% | 2.28% | 137.6 KiB | 0.247× | 10/10 |
| 95% | 0.02% | 0.02% | 150.4 KiB | 0.226× | 10/10 |

DCT reaches the 5% error requirement at 85% equation coverage, but the
representation is about 4× larger than native MXFP4. The next optimization
must reduce coefficient precision and metadata without breaking the error
bound, or find a basis with substantially greater concentration.

## Reproducibility

- Progressive benchmark workflow: https://github.com/VadiganEXE/MORPH/actions/runs/49681277730
- SVD and Kronecker workflow: https://github.com/VadiganEXE/MORPH/actions/runs/49680983452
- Benchmark sources:
  - `benchmarks/kimi_progressive_equations.py`
  - `benchmarks/kimi_progressive_svd.py`
  - `benchmarks/kimi_progressive_kron.py`
  - `benchmarks/kimi_progressive_dct.py`

**Current status:** the requested 5% error is achievable on these tiles with
some equation families, but none of the tested representations compresses
below the already-quantized native MXFP4 storage. No full-expert compression
claim is made.

## 2-D Haar-wavelet equations

A second fixed orthonormal basis was tested on the same ten tiles. Its
results were effectively identical to the DCT basis: mean weight/output
errors were 74.8%/74.6% at 5% equation coverage, 9.2%/9.3% at 70%, and
2.3%/2.3% at 85%. It met the 5% error target at 85% and 95% coverage, but
encoded sizes were again 137.6–150.4 KiB versus 34.8 KiB native MXFP4.
Haar did not improve compression.

- Haar benchmark workflow: https://github.com/VadiganEXE/MORPH/actions/runs/49681565915
- Source: `benchmarks/kimi_progressive_haar.py`

## DCT with 4-bit E2M1 equation coefficients

The cosine equations were also quantized to packed E2M1 nibbles with one FP16
scale per group of 32. This reduced encoded size, but it failed the 5% error
limit at every checkpoint on all ten tiles:

| Equation coverage | Mean weight error | Mean output error | Mean encoded size | Size vs native MXFP4 |
|---:|---:|---:|---:|---:|
| 5% | 75.07% | 75.35% | 30.6 KiB | 1.110× smaller |
| 10% | 66.82% | 67.04% | 32.4 KiB | 1.048× smaller |
| 20% | 53.16% | 53.20% | 36.0 KiB | 0.944× |
| 50% | 24.54% | 24.59% | 46.8 KiB | 0.726× |
| 70% | 13.25% | 13.30% | 54.0 KiB | 0.629× |
| 85% | 8.71% | 8.73% | 59.4 KiB | 0.572× |
| 95% | 7.91% | 7.94% | 63.0 KiB | 0.539× |

This is a useful size/error curve, but no checkpoint simultaneously meets the
5% error requirement and beats native MXFP4. The next test uses signed linear
int4 coefficient quantization instead of E2M1.

## Native MXFP4 entropy check

On the same ten real matrices, the mean E2M1 symbol entropy was 3.760 bits
per weight and the E8M0 scale entropy was 0.713 bits per scale (one scale per
32 weights). The independent-symbol estimate is about 3.782 bits per weight.
Lossless zlib reduced 5,849,088 native bytes to about 5,260,853 bytes per
matrix on average, only about 1.11×. This is consistent with the poor results
from low-rank and fixed-basis equations: these tiles do not show enough
redundancy for orders-of-magnitude lossless compression.
