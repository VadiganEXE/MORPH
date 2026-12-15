# Benchmarking protocol

A representation is accepted only when it improves the actual target workload.

Record:
- device, CPU model, accelerator model, driver and library versions;
- dtype, batch size, sequence length, warmup count and timed iterations;
- original and replacement latency distributions (median and p90);
- peak allocated memory and memory bandwidth where available;
- estimated arithmetic counts, clearly separated from measured latency;
- output error on calibration and held-out inputs.

For a linear block, compare the exact same input tensor against the original `torch.nn.functional.linear(x, W, bias)` and the replacement. Synchronize accelerators around timing. Benchmark multiple batch sizes: a factorized implementation may help at one batch size and lose at another.

Do not infer end-to-end transformer speedup from one matrix. Attention, normalization, residual paths, embedding lookup, and sampling remain in the model. Report per-block and end-to-end results separately.

The Kronecker baseline currently uses a full SVD on CPU during decomposition. That is an offline analysis cost, not an inference cost, but it can be expensive for large tensors. A truncated/randomized SVD and streaming Safetensors scanner are follow-on work.
