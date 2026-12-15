# Real Kimi K3.1 low-rank baseline

Run: [GitHub Actions 49677349243](https://github.com/VadiganEXE/MORPH/actions/runs/49677349243)

This run downloaded the public expert-index-0 bundle containing original
Kimi K3.1 MXFP4 expert tensors, decoded ten matrices from layers 1, 10, 11,
and 12, and tested randomized low-rank factorization at ranks 16, 32, 64,
and 128. Each fit retained the largest 5% of residual entries exactly in
FP32 and discarded the remaining residual.

The ten matrices were all either 3072×3584 or 3584×3072. Each native MXFP4
matrix stores 5,505,024 packed-value bytes plus 344,064 scale bytes:
5,849,088 bytes total. The corresponding decoded FP16 matrix is 22,020,096
bytes.

## Mean across the ten real matrices

| Rank | Encoded MB* | Compression vs native MXFP4 | Mean relative weight error | Mean relative activation-output error |
|---:|---:|---:|---:|---:|
| 16 | 3.791 | 1.543× | 0.8409 | 0.8406 |
| 32 | 4.004 | 1.461× | 0.8326 | 0.8319 |
| 64 | 4.430 | 1.320× | 0.8180 | 0.8176 |
| 128 | 5.282 | 1.107× | 0.7912 | 0.7906 |

*This first baseline run used the representation-size accounting before the
binary serializer was added. The later serializer adds a 28-byte header; the
difference is negligible at these matrix sizes. Subsequent runs validate the
actual serialized byte count.

At rank 64, average measured speedup versus CPU `torch.nn.functional.linear`
was 0.360× at batch 1, 0.530× at batch 16, and 0.477× at batch 64. Values
below 1× mean MORPH was slower.

## Conclusion

**This low-rank path fails the quality target.** The 5% residual count does
not imply 5% error: it retains only the largest residual entries, and the
remaining 95% residual still carries most of the matrix information. Relative
activation-output error remained about 82% at rank 64. Raising rank improved
error only modestly while erasing most of the storage advantage.

The apparent 4.97× ratio versus FP16 is not the relevant comparison for Kimi:
the original checkpoint is already MXFP4. Against native MXFP4 plus scales,
the measured advantage was only 1.1–1.5×, with unacceptable output error and
slower inference.

Do not use this representation for model replacement or claim it achieves the
requested compression. It is retained as a measured negative baseline.
