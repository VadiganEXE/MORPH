# 3-D equation block sweep results

## Run provenance

- GitHub Actions run: `49453722943` (successful)
- Code under test: separable 3-D fitter and cached four-GEMM direct forward
- Runtime: `ubuntu-latest`, Python 3.11, PyTorch `2.15.0+cpu`
- Dtype: float32
- Batch: 4
- Timing: 5 warmups, 20 measured repeats
- Sweep: cube side lengths 16, 32, 48, 64, 96, 128; degrees 1–4; smooth, mixed, and random controls
- Dense reference: `torch.nn.functional.linear(x.flatten(1), cube.flatten(1))`, not a slower multi-axis `einsum`

This is a CPU synthetic-tensor experiment. It is not a GPU result or a pretrained-transformer result.

## Main result: block size changes the outcome

For smooth synthetic cubes, the same equation representation crosses from slower than dense execution at small sizes to faster at larger sizes:

| Cube side | Best equation-only speedup | Relative output error |
|---:|---:|---:|
| 16 | 0.16x | approximately 2e-7 |
| 32 | 0.25x | approximately 2e-7 |
| 48 | 0.41x | approximately 6e-7 |
| 64 | 0.93x | approximately 2e-6 |
| 96 | 3.14x | approximately 5e-7 |
| 128 | 12.22x | approximately 5.4e-7 |

At 128³, degree 2:

- Dense GEMM: 0.3251 ms
- Equation direct forward: 0.02660 ms
- Speedup: 12.22x
- Relative weight error: 9.89e-8
- Relative output error: 5.40e-7
- Equation representation: 2,045 stored scalar values versus 2,097,152 dense values (about 1,025.5x fewer scalar values)
- One-time decomposition/validation: about 0.366 s

This supports the hypothesis that the equation method is inefficient at small block sizes but can become worthwhile at sufficiently large blocks—provided the block actually has the assumed smooth structure.

## Random and mixed controls

The speedup number alone is meaningless when the equation does not represent the tensor accurately.

At 128³, batch 4:

| Input | Degree | Equation-only speedup | Relative output error |
|---|---:|---:|---:|
| Smooth | 2 | 12.22x | 5.40e-7 |
| Smooth + 2% random noise | 1 | 12.87x | 2.07e-2 |
| Random | 3 | 11.82x | 9.99e-1 |

The random control is essentially unreconstructed. Its apparent 11.82x is not a valid speedup for equivalent computation.

## Does keeping the residual work?

The sweep retained the largest-magnitude residual entries in sparse COO form and measured the combined equation-plus-residual forward path.

At 128³, batch 4, degree 3:

| Input | Residual kept | Combined speedup vs dense | Relative output error |
|---|---:|---:|---:|
| Mixed | 0% | 11.60x | 2.07e-2 |
| Mixed | 1% | 1.06x | 1.98e-2 |
| Mixed | 5% | 0.23x | 1.75e-2 |
| Mixed | 10% | 0.12x | 1.52e-2 |
| Mixed | 20% | 0.059x | 1.12e-2 |
| Random | 0% | 11.82x | 9.99e-1 |
| Random | 1% | 0.85x | 9.54e-1 |
| Random | 5% | 0.21x | 8.66e-1 |
| Random | 10% | 0.10x | 7.83e-1 |
| Random | 20% | 0.056x | 6.24e-1 |

The sparse residual does not recover useful accuracy at a compute advantage. Keeping more random residual entries makes execution dramatically slower; keeping few entries leaves large output error. The user's residual idea is viable only if real residuals are naturally sparse or otherwise structured—not merely because the equation represents 90–95% of the tensor's entries or values.

The current benchmark also reports byte-accurate residual storage in later runs. COO indices are int64, so sparse storage has substantial per-entry overhead; a nonzero is not equivalent to one float32 value.

## Implementation changes

1. Replaced the full `(nx*ny*nw) × feature_count` design matrix and its global pseudoinverse with three independent per-axis pseudoinverses and sequential tensor contractions.
2. Removed the quartic-size identity allocation from validation reconstruction.
3. Replaced the original many-`einsum` hierarchical forward path with a compact sequence of batched matrix multiplications:
   - project input across the two input-coordinate bases;
   - contract the compact coefficient matrix;
   - project into output coordinates.
4. Cache concatenated bases and the flattened coefficient matrix so forward does not rebuild them on every call.
5. Added large non-cubic, random-control, batched-leading-dimension, and unbatched tests.

## Decision

- Keep the 3-D equation candidate. Large, genuinely smooth blocks can meet the 10x target in this CPU synthetic case.
- Do not apply it indiscriminately to random-looking blocks.
- Do not use a dense residual; it forfeits the compute saving.
- Do not use the current sparse COO residual as the default correction. It is too slow and too inaccurate at practical residual fractions.
- The next decisive experiment is tiling actual pretrained transformer matrices into candidate 3-D blocks, fitting each tile, and measuring activation-weighted output error plus real layer latency. Synthetic success does not establish that transformer weights have this structure.
