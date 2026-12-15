# Runtime scaling benchmark

`runtime_scaling.py` measures median direct-evaluator latency against `torch.nn.functional.linear` at batch sizes 1, 4, 16, 32, 64, and 128. It reports serialized representation size and output error, and includes a random-weight control. The CI workflow runs this benchmark after the additive stress test.
