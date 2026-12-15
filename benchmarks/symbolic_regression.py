import argparse
import json
import torch
import torch.nn.functional as F
from morph.symbolic import symbolic_regression


def make_matrix(kind, n, m, seed):
    g = torch.Generator().manual_seed(seed)
    if kind == "random":
        return torch.randn(n, m, generator=g, dtype=torch.float32)
    i = torch.linspace(-1, 1, n)[:, None]
    j = torch.linspace(-1, 1, m)[None, :]
    structured = 2 * torch.sin(2 * torch.pi * i) * torch.cos(3 * torch.pi * j)
    if kind == "mixed":
        return structured + 0.15 * torch.randn(n, m, generator=g)
    return structured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--terms", type=int, default=24)
    parser.add_argument("--report", default="morph-symbolic-results.json")
    args = parser.parse_args()
    results = []
    for kind in ("structured", "mixed", "random"):
        w = make_matrix(kind, args.size, args.size, 123)
        layer, report = symbolic_regression(w, max_terms=args.terms, residual=True)
        x = torch.randn(1, args.size)
        with torch.no_grad():
            dense = F.linear(x, w)
            actual = layer(x)
            equation = layer.equation_forward(x)
            dense_ms = timed(lambda: F.linear(x, w))
            morph_ms = timed(lambda: layer(x))
        results.append({
            "kind": kind, **report.__dict__,
            "dense_ms": dense_ms, "complete_morph_ms": morph_ms,
            "output_relative_error": float((actual-dense).norm() / dense.norm().clamp_min(1e-30)),
            "equation_output_norm": float(equation.norm()),
            "storage_ratio": (report.equation_parameters + report.residual_parameters) / w.numel(),
        })
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


def timed(fn, repeats=30):
    import time
    for _ in range(5):
        fn()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter()-start)*1000/repeats


if __name__ == "__main__":
    main()
