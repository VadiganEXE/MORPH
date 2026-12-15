"""2048x2048 FP16 complete-path benchmark on CPU.

Uses a real transformer-shaped matrix size and a random Gaussian weight block.
The degree-zero equation is deliberately simple; the dense residual remains
included so this measures the actual equation-plus-residual cost.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from morph.coordinate import decompose_equation_table
from morph.sequential import SequentialEquationLinear


def median_ms(fn, warmup: int = 5, repeats: int = 20) -> float:
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        values = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            fn()
            values.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(values)


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(20261215)
    size = 2048
    weight = torch.randn(size, size, dtype=torch.float16)
    stage, _ = decompose_equation_table(weight, degree_out=0, degree_in=0)
    residual = (weight.double() - stage.dense_weight().double()).half()
    model = SequentialEquationLinear([stage], residual)
    model.eval()

    stage_runtime = model.stages[0]
    def equation_only(x: torch.Tensor) -> torch.Tensor:
        return stage_runtime(x.float()).half()

    result = {
        "shape": [size, size],
        "weight_dtype": "float16",
        "input_dtype": "float16",
        "device": "cpu",
        "threads": 1,
        "synthetic_distribution": "standard_normal",
        "equation_parameters": sum(t.numel() for t in stage_runtime.buffers()),
        "residual_parameters": 0 if model.residual is None else model.residual.numel(),
        "residual_fraction": 0.0 if model.residual is None else model.residual.numel() / weight.numel(),
        "dense_weight_bytes": weight.numel() * weight.element_size(),
        "complete_state_bytes": sum(t.numel() * t.element_size() for t in model.state_dict().values()),
        "batches": [],
    }

    for batch in (1, 4, 16):
        x = torch.randn(batch, size, dtype=torch.float16)
        dense16 = lambda: F.linear(x, weight)
        dense32 = lambda: F.linear(x.float(), weight.float()).half()
        eq = lambda: equation_only(x)
        complete = lambda: model(x)
        reference = dense16()
        actual = complete()
        denominator = torch.linalg.vector_norm(reference.float()).clamp_min(1e-30)
        error = float(torch.linalg.vector_norm(actual.float() - reference.float()) / denominator)
        row = {
            "batch": batch,
            "dense_fp16_ms": median_ms(dense16),
            "dense_fp32_accumulation_ms": median_ms(dense32),
            "equations_only_ms": median_ms(eq),
            "complete_equations_plus_residual_ms": median_ms(complete),
            "relative_output_error_vs_dense_fp16": error,
        }
        row["complete_speedup_vs_dense_fp16"] = row["dense_fp16_ms"] / row["complete_equations_plus_residual_ms"]
        result["batches"].append(row)

    Path("morph-sequential-2048-results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
