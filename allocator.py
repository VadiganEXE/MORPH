"""MORPH v2 — MILP budget allocation across experts.

Decision per (layer, expert): keep BF16 (precise) or compress to MXFP4
code tables. Budgets are byte budgets on the routed-expert bytes.
Constraint: >= k experts per layer stay high precision.

Solved with scipy.optimize.milp (HiGHS): variables x[L,E] in {0,1},
1 = compressed. Maximize sum(x * sensitivity) s.t. bytes(x) <= budget
and per-layer count of (1-x) >= k.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from morph_common import load_config, save_json  # noqa

OUT = "/home/z/my-project/morph_out"


def allocate(sens: dict, per_expert_bytes: int, total_bytes: int, budgets=(0.25, 0.40, 0.50), k_min=2, n_layers=24, n_experts=32):
    from scipy.optimize import milp, LinearConstraint, Bounds

    keys = list(sens.keys())
    N = len(keys)
    s = np.array([sens[k] for k in keys])
    # compressing an expert costs bytes_gain = bf16 - coded bytes; keeping
    # costs bf16. We express the budget on TOTAL expert bytes:
    # total = sum(bf16 for kept) + sum(coded for compressed)
    coded = int(per_expert_bytes * 0.266) + 1  # measured ratio 0.266
    # budget constraint: kept*bf16 + compressed*coded <= budget*total
    results = {}
    for b in budgets:
        cap = int(total_bytes * b)
        # vars: x=1 -> compressed. cost per var: coded if 1 else bf16.
        # Encode as: total_bytes_after = total - sum(x * (bf16 - coded))
        gain = per_expert_bytes - coded
        A = np.zeros((1, N))
        A[0, :] = gain  # bytes saved by compressing
        # saved must be >= total - cap
        need = total_bytes - cap
        # objective: minimize sum(x * sensitivity) — compress the LEAST
        # sensitive experts, keep the most sensitive ones in BF16
        c = s  # scipy minimizes c.x
        integrality = np.ones(N)
        lb = np.zeros(N)
        ub = np.ones(N)
        cons = [LinearConstraint(A, lb=need, ub=np.inf)]  # save >= need
        # per-layer: number of KEPT (x=0) >= k_min => sum x <= E - k_min
        for L in range(n_layers):
            row = np.zeros((1, N))
            idxs = [i for i, k in enumerate(keys) if int(k.split(",")[0]) == L]
            row[0, idxs] = 1
            cons.append(LinearConstraint(row, lb=-np.inf, ub=n_experts - k_min))
        res = milp(
            c=c,
            constraints=cons,
            integrality=integrality,
            bounds=Bounds(lb, ub),
        )
        if not res.success:
            raise RuntimeError(f"MILP infeasible for budget {b}: {res.message}")
        x = np.round(res.x).astype(int)
        plan = {keys[i]: int(x[i]) for i in range(N)}
        n_comp = int(x.sum())
        bytes_after = total_bytes - int((x * gain).sum())
        results[str(b)] = {
            "budget": b,
            "n_compressed": n_comp,
            "n_kept_bf16": N - n_comp,
            "bytes_after": bytes_after,
            "ratio_of_routed": bytes_after / total_bytes,
            "plan": plan,
        }
        print(f"budget {b:.0%}: compress {n_comp}/{N} experts -> {bytes_after/1e9:.3f} GB ({bytes_after/total_bytes:.1%} of routed bytes)")
    return results


def main():
    cfg = load_config()
    sens = json.load(open(os.path.join(OUT, "sensitivity.json")))
    inv = json.load(open(os.path.join(OUT, "inventory.json")))
    total = inv["routed_expert_bytes"]
    per_expert = total // (24 * 32)
    budgets = cfg["allocator"]["budgets"]
    k_min = cfg["allocator"]["min_high_prec_per_layer"]
    res = allocate(sens, per_expert, total, budgets, k_min)
    save_json(os.path.join(OUT, "allocation.json"), res)


if __name__ == "__main__":
    main()
