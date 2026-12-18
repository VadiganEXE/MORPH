# MORPH fork of llama.cpp — delta vs upstream

Upstream: **ggml-org/llama.cpp master @ `630552e`** ("tests: fix CI, run
test_share_prompt without op offload (#35107)"), cloned 2026-12-18.

## 1. Qwen3.5-MoE / GDN support: VERIFIED IN UPSTREAM (no patch needed)

Model: `luvette/Qwen3.5-2B-MoE-A1.3B-abliterated`
(`Qwen3_5MoeForCausalLM`, model_type `qwen3_5_moe_text`, transformers 5.24.1).

Verified against upstream source — evidence, not guesses:

| Piece | Status | Evidence |
|---|---|---|
| HF converter registration | present | `conversion/__init__.py:317` maps `Qwen3_5MoeForCausalLM`; `conversion/qwen.py:887` `@ModelBase.register("Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoeForCausalLM")` |
| GDN tensor mapping (`linear_attn.*`) | present | `conversion/qwen.py` `_LinearAttentionVReorderBase`: `in_proj_qkv` (q/k/v row split), `in_proj_z`, `in_proj_a/b`, `A_log`, `dt_bias`, `conv1d`, `out_proj`; V-head row reordering only when `num_k_heads != num_v_heads` (this model: 16 == 16 → no-op) |
| Interleaved MRoPE | present | `_Qwen35MRopeMixin`, default sections `[11, 11, 10, 0]` — matches this checkpoint's `mrope_section [11, 11, 10]` |
| Runtime arch | present | `LLM_ARCH_QWEN35MOE "qwen35moe"` (`src/llama-arch.cpp:47`); `src/models/qwen35moe.cpp` loads GDN (`attn_qkv/attn_gate/ssm_conv1d/ssm_dt/ssm_a/ssm_beta/ssm_alpha/ssm_norm/ssm_out`), MoE experts + router, shared expert + shared gate, tied output, optional MTP |
| Hybrid layer pattern | matches | `qwen35moe.cpp` default: full attention every 4th layer (3, 7, 11, …) — identical to this checkpoint's `layer_types` (18 linear + 6 full at 3,7,11,15,19,23) |

**Known-working drop-in baseline path (no fork needed for this):**

```bash
# 1. convert (stock converter; torch + gguf-py from the repo)
python3 convert_hf_to_gguf.py <model_dir> --out-file qwen35-2b-moe.gguf --outtype bf16
# 2. run
./llama-cli -m qwen35-2b-moe.gguf --temp 0 -p "What is your name?"
```

## 2. Fork delta (this repo): MORPH storage -> GGUF, phase 1

The MORPH tool (`VadiganEXE/MORPH`) stores the checkpoint as a **lossless
bit-plane pack** (`lossless.pack`, 2,793,616,851 B for this model,
2,672/2,672 tensors byte-exact vs the original BF16). This fork adds:

- `tools_morph/morph_to_safetensors.py` — regenerates a complete HF-format
  model directory **purely from the MORPH pack** (small config/tokenizer
  files copied alongside; the original safetensors checkpoint is NOT
  required). Pure Python + numpy + zstandard; writes safetensors directly
  (no torch). Verified: 1,286/1,286 exported tensors byte-identical in a
  1.32 GB partial export test.

Phase-1 pipeline (MORPH pack as single source of truth):

```
checkpoint --(morph encode)--> lossless.pack
          --(tools_morph/morph_to_safetensors.py)--> HF dir
          --(stock convert_hf_to_gguf.py)--> GGUF
          --(stock llama-cli)--> inference
```

Decode is exact, so GGUF output is identical to converting the original
checkpoint directly. Full export needs ~3.8 GB free disk for the
intermediate HF dir; per-tensor decode RAM stays <= ~250 MB (segments).

## 3. Phase 2 outline: run MORPH tables directly in llama.cpp (not built yet)

If we want the pack consumed natively (no intermediate files), the changes
would be:

1. **New ggml type** `GGML_TYPE_MORPH` in `ggml/include/ggml.h` +
   `src/ggml-*.cpp` type traits (block size = record header + 16 plane
   blobs; `blck_size_interleave`-style metadata per tensor:
   n_words, per-plane method+len, segment table).
2. **CPU decode kernel** in `src/ggml-cpu/`: per-segment zstd decompress of
   the 16 bit-planes + vectorized bit recombine to BF16 (this is exactly the
   measured 70.8 MB/s reference path; SSE/AVX2 bit-slicing would lift it).
   Simplest integration: dequantize-on-load hook in
   `llama-model-loader`/`llama-model.cpp` — stream-decode each tensor to
   GGML_TYPE_BF16 at load time (exact, zero new kernels in the hot path,
   ~40 s model load at current speed). This is the recommended first cut.
3. **Fused kernel** (later): ggml unary/mulmat callbacks that decode tiles
   on the fly, keeping only plane bytes resident — the memory win over
   BF16 is the 26.0% pack size plus no full-weight residency.
4. **CUDA path** (later): `src/ggml-cuda/` dequant kernel mirroring the CPU
   one; planes are device-resident, tiles recombined in shared memory.

Phase 1 already delivers "MORPH tables feed llama.cpp" with zero C++
changes and exact weights; phase 2 is a performance/residency upgrade.
