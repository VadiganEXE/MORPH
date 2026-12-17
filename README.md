# MORPH v2 — Lossless MXFP4 Compression for Qwen3.5-2B-MoE

Real-model MoE compression pipeline (no synthetic shortcuts): quantize routed
experts to MXFP4 (E2M1 codes + E8M0 block scales), encode per-code coordinate
tables T_k with MDL-pruned positional rules + exception lists, verify
bit-exactness, and measure the actual model end-to-end.

**Target model:** `luvette/Qwen3.5-2B-MoE-A1.3B-abliterated`
(24 layers; 18 GDN linear-attention + 6 full-attention; 32 experts/layer,
top-12; hidden 2048; moe_inter 192; vocab 248320).

## Results (this run)

| Stage | Result |
|---|---|
| Inventory | 3.776 GB total; routed experts 1.812 GB (48.0%); backbone 1.964 GB |
| Codec | bit-exact on all 5592 compressed projections; expert bytes → 26.6% (RAW4 path) |
| MILP allocation | 32%/40%/50% tiers → 712/628/524 of 768 experts compressed (≥2 BF16/layer) |
| Bundles | 446.2 / 393.5 / 328.2 MB, every projection verified bit-exact |
| Runtime engine | validated vs transformers: max logit diff 4.3e-7, greedy ids identical |
| Real-model decode | 0.21 tok/s CPU (fp32, streaming), peak RSS 3.3 GB |

Budget note: a 25% routed-byte budget is infeasible in Phase 1 — full MXFP4
compression of every expert is already 26.6% and ≥2 kept experts/layer puts
the floor at ~31%. Tiers are 32/40/50%.

## Modules

- `morph_common.py` — MXFP4 E2M1/E8M0 quantization (round-to-nearest via
  midpoint boundaries), streaming safetensors access (torch backend, bf16→
  fp32 rows on demand), vectorized varints.
- `code_tables.py` — per-code tables T_k (partition of coordinates),
  MDL-pruned rules (1D strides, 2D grids, row/col spans, modulo), exception
  lists, sparse varint deltas / indicator RLE / dense RAW4 fallback,
  E8M0 scales with byte-RLE, bit-exact verification.
- `inventory.py` — streaming byte census per category.
- `sensitivity.py` — per-(layer, expert) quantization-error proxy over all
  768 experts.
- `allocator.py` — scipy MILP (HiGHS): byte budget + ≥k BF16 experts/layer,
  minimizing compressed sensitivity (keep the most sensitive in BF16).
- `packer.py` — bundle builder (zlib-free zip of serialized encodings),
  decode-verify of every projection.
- `router_tune.py` — optional RFT: per-layer router logit distillation.
- `runtime.py` — faithful fp32 CPU engine: gated full attention (per-head
  q/gate split, partial RoPE with duplicated-halves cos), GDN gated delta
  rule (silu conv, l2norm q/k, decay/beta recurrence), MoE top-12 softmax
  router + shared expert; embedding/logits streamed row-wise.
- `benchmark.py` — tok/s, RSS, PPL, greedy agreement per tier.

## Usage

```bash
python3 morph/inventory.py     # byte census -> morph_out/inventory.json
python3 morph/sensitivity.py    # 768 expert scores
python3 morph/allocator.py     # MILP tiers -> morph_out/allocation.json
python3 morph/packer.py        # bundles + bit-exact verify -> download/
python3 morph/router_tune.py   # optional RFT
python3 morph/benchmark.py     # engine benchmarks per tier
python3 morph/runtime.py       # sanity: greedy decode on the real model
```

Validation harness: `scripts/validate_runtime.py` (tiny random-weight
checkpoint of the same architecture, compared against transformers).

Requires: torch (CPU), transformers ≥ 5.27 (qwen3_5_moe), safetensors,
scipy, numpy, pyyaml.
