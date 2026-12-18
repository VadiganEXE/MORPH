# MORPH v2 — Lossless Bit-Plane Codec for Qwen3.5-2B-MoE (llama.cpp as base engine)

MORPH table-encodes **100% of a BF16 checkpoint with zero quantization**, proves
the decode is **byte-exact against the original checkpoint**, and treats
quantization as someone else's decision. llama.cpp is the base engine; MORPH's
numpy runtime is a reference/verification path.

Model: `luvette/Qwen3.5-2B-MoE-A1.3B-abliterated` — 2,672 BF16 tensors,
3,776,331,392 bytes. Architecture (`Qwen3_5MoeForCausalLM`): 24 layers =
18 GDN linear attention + 6 full attention; 32 experts top-12 (intermediate
192); shared expert (intermediate 32); tied embeddings (vocab 248,320).

## Honest numbers (lossless, verified)

| Family | BF16 bytes | Packed bytes | Ratio |
|---|---:|---:|---:|
| routed experts | 1,811,939,328 | 1,333,555,074 | 0.736 |
| embeddings (tied lm_head) | 1,017,118,720 | 758,982,947 | 0.746 |
| GDN linear attention | 758,224,512 | 566,547,327 | 0.747 |
| softmax attention | 176,166,912 | 132,143,815 | 0.750 |
| shared expert | 9,535,488 | 2,448 | 0.0003 |
| router gate | 3,145,728 | 2,250,141 | 0.715 |
| norms | 200,704 | 135,099 | 0.673 |
| **TOTAL** | **3,776,331,392** | **2,793,616,851** | **0.7398** |

- **2,672/2,672 tensors decode byte-exact** vs the original BF16 checkpoint
  (`verify.json`, full streaming sweep).
- 26.0% lossless reduction. That is the honest lossless floor for trained
  BF16 weights: mantissa bit-planes are near-random; sign/exponent planes and
  structure compress well.
- The shared expert packs to 2,448 bytes from 9.5 MB because this is an
  *abliterated* model — the shared expert is (near-)constant.
- **Nothing here is <1 GB, and lossless encoding never will be.** Sub-1 GB
  footprints require quantization — which this tool no longer performs.

## Terminology (fixed)

- **Lossless** means: decoded bytes == original BF16 checkpoint bytes. Nothing
  else. The pre-rework README called MXFP4 "lossless" — that was wrong
  (bit-exact decode of an *already-quantized* tensor is not lossless
  compression of the checkpoint). The legacy MXFP4/MXFP3 machinery still exists
  but is **explicitly lossy, experimental, and off by default**
  (`experimental_quant` in `config.yaml`).

## Codec (`codec_lossless.py`)

Every BF16 weight is split into **16 one-bit coordinate planes** — each weight
occupies exactly 1 bit per plane (the literal "every weight is one bit"
layering). Per plane the best of {zstd, raw}; per tensor the best of
{bit-plane split, whole-tensor zstd, raw} — so output is never meaningfully
bigger than input. Tensors > 192 MiB are stored as **segments** (~96 MiB each)
so decode RAM stays bounded for any tensor size.

Record strategies: `0` RAW, `1` ZSTD-whole, `2` PLANES (16 × method+len +
payloads), `3` SEGMENTS (list of self-contained sub-records).

## Modules

| File | Role |
|---|---|
| `codec_lossless.py` | the codec: encode/decode/verify + `LosslessStore` runtime |
| `inventory.py` | 7-family byte inventory of the checkpoint (torch-free) |
| `benchmark.py` | default: honest lossless report; `legacy`: old lossy path |
| `runtime.py` | numpy reference engine; **default weights=`lossless`** (fast chunked decode + LRU cache, segment-aware, torch-free) |
| `morph_common.py` | shared loaders + legacy MXFP4/MXFP3 bit utilities |
| `code_tables.py`, `allocator.py`, `sensitivity.py`, `packer.py`, `router_tune.py`, `bucketed_kernel.py`, `bundle_store.py` | legacy **lossy** MXFP4 experiments — kept, off by default |
| `scripts/` | download / validation helpers |

## Usage

```bash
pip install zstandard          # only hard dependency (numpy assumed)

python3 codec_lossless.py <model_dir> <pack_dir> write    # encode all 2672 tensors
python3 codec_lossless.py <model_dir> <pack_dir> verify    # full byte-exact sweep
python3 benchmark.py                                     # honest family/verify report
python3 runtime.py                                       # greedy smoke (needs transformers)
```

## Audit of the pre-rework commits (`5bd1392`, `f97f9aa`)

- `5bd1392`: routed experts (48.0% of bytes) through the **lossy** MXFP4/RAW4
  codec; **52.0% left raw**. Fast bucketed kernel orphaned; README titled the
  path "Lossless MXFP4". It was not lossless (bit-exact only vs the
  already-quantized tensors).
- `f97f9aa` ("Phase 2"): whole-model coverage but at **3-bit/4-bit codebooks
  (MXFP3/MXFP4)** → 0.816 GB (21.6%). This is the "3 bit" build: full
  coverage, but quantized — "bit-exact" still meant exact reconstruction of
  the coded values, not of the BF16 checkpoint.
- This commit replaces both phases: **no quantization anywhere**, 100%
  coverage, byte-exactness against the original BF16 checkpoint.

## Base engine: llama.cpp

llama.cpp is the base engine. Verified: **upstream master already supports
`Qwen3_5MoeForCausalLM` end-to-end** (converter registration
`conversion/qwen.py:887`, runtime graph `src/models/qwen35moe.cpp`, arch
`qwen35moe` — including the GDN `linear_attn.*` tensors, hybrid layer
pattern, interleaved MRoPE, MoE + shared expert, tied embeddings). So the
known-working baseline is: stock `convert_hf_to_gguf.py` → stock
`llama-cli`.

`llama.cpp/` in this repo is our fork (upstream master + MORPH delta — see
`llama.cpp/MORPH_PATCH.md`): the fork adds `tools_morph/morph_to_safetensors.py`,
which regenerates the HF model directory **purely from the MORPH lossless
pack**, making the pack the single source of truth:

checkpoint → `lossless.pack` → HF dir (from pack alone) → stock GGUF
converter → `llama-cli`. Phase 2 (native in-engine MORPH tables: a
`GGML_TYPE_MORPH` type + decode-at-load hook, then fused kernels) is
outlined in `llama.cpp/MORPH_PATCH.md`.
