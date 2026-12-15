# Low-rank separable equation path

MORPH now has a second representation family in `morph.low_rank`, independent
of the modular polynomial equation-cover fitter.

For a matrix (W \in \mathbb{R}^{m\times n}), it discovers a rank-(r)
separable representation:

[
W \approx UV + R_k,
\qquad U\in\mathbb{R}^{m\times r},\quad
V\in\mathbb{R}^{r\times n}.
]

For an activation row (x), inference evaluates:

[
xW^T \approx (xV^T)U^T + xR_k^T.
]

The residual term is evaluated from a sparse list of retained entries. The
serialized representation accounts for the residual as a bitset plus FP32
correction values; runtime expands selected offsets to integer indices.

## Important meaning of the 5% residual budget

`residual_fraction=0.05` retains the 5% largest-magnitude entries of the
post-factorization residual **exactly**. The other 95% of that residual is
discarded. This is lossy, not lossless. The implementation reports:

- relative weight reconstruction error;
- relative activation-output error on supplied activations;
- factor bytes, residual bitmap bytes, residual value bytes;
- storage against FP16 and, in the Kimi benchmark, against native MXFP4+scale
  storage;
- measured dense-GEMM versus MORPH operator latency.

Do not interpret "5% residual" as "5% total error" or "95% of original weights
are reproduced exactly". The output-error metric is the relevant check for
operator behavior.

## Real-weight benchmark

`benchmarks/kimi_real_weights.py` downloads the public expert-index-0 slice
from `AlephFunk/Kimi-K3.1-Pro-expert-slices-0-15`, decodes the original
MXFP4 E2M1 values and E8M0 group-of-32 scales, then tests ten original matrices
from layers 1, 10, 11, and 12. Each matrix is swept at ranks 16, 32, 64, and
128 with a 5% residual budget. Rank 64 also measures batch 1, 16, and 64
latency. The workflow uploads the JSON result as an artifact.

The Kimi source slice contains original packed weights and scales copied from
the model checkpoint; the benchmark does not substitute synthetic matrices.
The source bundle is about 1.61 GB. The benchmark does not claim end-to-end
model quality because it tests individual matrix operators, not full expert
SwiGLU outputs or routed-model perplexity.
