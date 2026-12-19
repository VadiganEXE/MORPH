# MORPH — Native Lossless Weight Codec for GGUF (llama.cpp as base engine)

**MORPH is representation-lossless.** It packs the ORIGINAL encoded bytes of
every tensor — exact FP16/BF16 bit patterns, exact native Q4_K/Q5_0/Q6_K/Q8_0
block data (packed values, scales, minimums, format fields) — and decodes
them back byte-for-byte. It never dequantizes, never re-quantizes, and never
silently converts formats. Every tensor keeps its own GGML type; the rebuilt
GGUF is structurally identical to the original and inference-equivalent.

Default path (spec-compliant): `codec_native.py`. The older 4-bit "hybrid"
(`codec_hybrid.py`) is a LOSSY experiment kept only for the record — see the
honest results below (it violates the lossless contract by design).

**Verified end-to-end on the mradermacher GGUFs (2026-12-19):**

| source | pack | byte-exact | rebuilt vs original | chat output |
|---|---:|---|---|---|
| Q4_K_M (1.34 GB) | 1,277,867,340 B (0.9619) | 440/440 tensors | all 1,328,512,256 data bytes + 59 KV fields IDENTICAL | token-for-token identical (greedy, 3 prompts) |
| F16 (3.79 GB) | 2,792,111,591 B (0.7385) | 440/440 tensors | identical (manifest-verified: 3,780,672,768 data bytes + 59 KV fields) | token-for-token identical (greedy, 3 prompts) |

The Q4_K_M result answers the 120 MB target honestly: native Q4_K block data
is already high-entropy packed quantization — the best LOSSLESS squeeze found
is ~4% (scales/metadata compress; the packed quants do not). 120 MB would
require lossy re-quantization, which this tool now refuses to do silently.

**v3 is the hybrid the project spec called for: one pipeline, not split.**
Every BF16 weight becomes exactly **4 bits** (8x smaller than the 2-byte
source); each distinct code gets its own **position table** (1 bit per cell
bitmap, equations, explicit deltas, or RLE — whichever is smallest); and the
per-tensor winner competes against entropy-coded dense fallbacks. The whole
3.77 GB checkpoint lands at **520,704,369 B (0.1379, 2.206 bits/weight,
7.26x) — under the 600 MB cap with 108,441,231 B headroom**, with
**2,672/2,672 tensors codes-exact**.

Model: `luvette/Qwen3.5-2B-MoE-A1.3B-abliterated` — 2,672 BF16 tensors,
3,776,331,392 bytes, 1,888,165,696 weights. llama.cpp is the base engine.

## Hybrid architecture (v3, `codec_hybrid.py`)

```
BF16 tensor -> 4-bit uniform codes (per tensor: lo + scale, 8 B)
   |
   +-- per-code position tables  (value stored once per table)
   |     equations: stride/grid/row-span/col-span/modulo rules + exception
   |                lists, MDL-gated (a rule is kept only when it covers
   |                more than it costs — verified exact)
   |     bitmap:   1 bit per cell  ("positions are just 1 bit")
   |     delta:    sorted positions, varint gaps (explicit list)
   |     rle:      run-length indicator stream (compressed sequence)
   |
   +-- dense fallbacks competing per tensor:
         packed 4-bit nibbles (flat 0.5 B/elem)
         zstd(level 16) of the packed nibble stream  <- usually wins
         zstd bit-planes of the code stream
   -> smallest valid representation is kept; residuals, rule fields,
      table headers and scales all count toward bytes
```

Tensors > 192 MiB are stored as ~96 MiB self-contained segments (RAM
bounded). The 600 MB cap is enforced at pack level (`max_pack_mb`), with an
honest verdict at write time — never silently truncated.

## Honest numbers (hybrid, verified)

| family | BF16 bytes | packed bytes | ratio | bits/weight |
|---|---:|---:|---:|---:|
| routed experts | 1,811,939,328 | 246,958,129 | 0.1363 | 2.181 |
| embeddings (tied lm_head) | 1,017,118,720 | 169,930,315 | 0.1671 | 2.673 |
| GDN linear attention | 758,224,512 | 85,198,074 | 0.1124 | 1.798 |
| softmax attention | 176,166,912 | 18,216,096 | 0.1034 | 1.654 |
| shared expert | 9,535,488 | 3,024 | 0.0003 | 0.005 |
| router gate | 3,145,728 | 364,650 | 0.1159 | 1.855 |
| norms | 200,704 | 34,081 | 0.1698 | 2.717 |
| **TOTAL** | **3,776,331,392** | **520,704,369** | **0.1379** | **2.206** |

- 2,672/2,672 tensors decode **codes-exact** vs re-quantization (`verify.json`).
- 6,386 position tables kept (equations/bitmaps/deltas/RLE) where they beat
  the dense stream; the entropy stage (zstd-16 on packed codes) captures
  adjacent-weight correlation and lands **below** the per-family order-0
  code entropy on experts (2.181 vs 2.509 bits/weight).
- Decode throughput 117.9 MB/s, peak RSS 1.07 GB.
- The pure 4-bit floor alone (packed nibbles, no tables/entropy) is 944 MB —
  OVER the cap. The hybrid's tables + equations + entropy stage is what
  takes it to 520.7 MB.

## Terminology (fixed)

- **Codes-exact**: decoded codes == re-quantized codes for every tensor.
  The 4-bit uniform grid is a LOSSY representation of the BF16 checkpoint
  (rel-L2 per family: embeddings 0.413, experts 0.557, GDN 0.685,
  attention 0.675, router 0.293, norms 0.055). Per-tensor uniform 16 levels
  on heavy-tailed weights waste range on outliers; block-scaled grids
  (MXFP4's E8M0 per-32 scales, or per-row scales) are the known quality
  lever for future work — at a small metadata cost.
- **Lossless** (v2 below) means decoded bytes == original BF16 bytes — kept
  available as `codec.mode: lossless`. The pre-rework README called MXFP4
  "lossless" — that was wrong. v3 continues the honest terminology: the
  hybrid is exact about the coded form, lossy about the checkpoint.

## v2 lossless codec (`codec_lossless.py`) — kept, optional

- **2,672/2,672 tensors decode byte-exact** vs the original BF16 checkpoint
  (`verify.json`, full streaming sweep).
- 26.0% lossless reduction (2,793,616,851 B / 3,776,331,392 B). That is the
  honest lossless floor for trained BF16 weights: mantissa bit-planes are
  near-random; sign/exponent planes and structure compress well.
- The shared expert packs to 2,448 bytes from 9.5 MB because this is an
  *abliterated* model — the shared expert is (near-)constant.
- **Nothing lossless is <1 GB, and lossless encoding never will be.** Sub-1 GB
  footprints require quantization — which the v3 hybrid now performs
  (520.7 MB, above).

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
| `codec_hybrid.py` | **v3 hybrid codec**: 4-bit values + position tables + equations, pack/verify/benchmark entry; accepts HF safetensors dirs AND `.gguf` files |
| `gguf_store.py` | GGUF input adapter (dequant on demand -> BF16) with GGUF-name family classification |
| `pack_to_gguf.py` | hybrid pack -> runnable GGUF bridge (llama.cpp compatibility layer) |
| `benchmark_hybrid.py` | hybrid family report + 600MB cap verdict + entropy floor |
| `codec_lossless.py` | v2 lossless codec: encode/decode/verify + `LosslessStore` runtime |
| `inventory.py` | 7-family byte inventory of the checkpoint (torch-free) |
| `benchmark.py` | default: honest lossless report; `legacy`: old lossy path |
| `runtime.py` | numpy reference engine; default weights=`lossless` (fast chunked decode + LRU cache, segment-aware, torch-free) |
| `morph_common.py` | shared loaders + legacy MXFP4/MXFP3 bit utilities |
| `code_tables.py` | per-code table machinery: rules (equations), delta/RLE/bitmap streams — used by the v3 hybrid |
| `allocator.py`, `sensitivity.py`, `packer.py`, `router_tune.py`, `bucketed_kernel.py`, `bundle_store.py` | legacy **lossy** MXFP4 experiments — kept, off by default |
| `scripts/` | download / validation helpers |

## Usage

```bash
pip install zstandard gguf         # hard deps (numpy assumed)

# DEFAULT (representation-lossless, format-preserving):
python3 codec_native.py <model>.gguf <pack_dir> all      # encode + byte-exact verify
python3 native_pack_to_gguf.py <pack_dir> <model>.gguf <out>.gguf   # exact rebuild
python3 scripts/test_native.py                          # synthetic roundtrip test
# (proven on Q4_K_M + F16: packs decode byte-exact; rebuilt files carry
#  identical tensor types/ne/data and all metadata; greedy chats are
#  token-for-token identical to the originals)

# A) original HF safetensors checkpoint (BF16)
python3 codec_hybrid.py <model_dir> <pack_dir> write 4    # encode all tensors
python3 codec_hybrid.py <model_dir> <pack_dir> verify 4    # codes-exact sweep

# B) any llama.cpp GGUF (F16, Q4_K_M, ...) — the stock-GGUF input path
python3 codec_hybrid.py <model>.gguf <pack_dir> write 4    # dequant -> BF16 -> tables
python3 codec_hybrid.py <model>.gguf <pack_dir> verify 4

python3 benchmark_hybrid.py 4 <pack_dir>                # family report + cap verdict

# llama.cpp bridge: rebuild a runnable GGUF purely from the pack
# (template GGUF supplies metadata; EVERY weight comes from the pack)
python3 pack_to_gguf.py <pack_dir> <template>.gguf <out>.gguf --outtype q8_0
./llama-completion -m <out>.gguf -p "..."                # chat from the pack

# v2 lossless path (kept):
python3 codec_lossless.py <model_dir> <pack_dir> write    # encode all 2672 tensors
python3 codec_lossless.py <model_dir> <pack_dir> verify    # full byte-exact sweep
python3 benchmark.py                                     # honest family/verify report
python3 runtime.py                                       # greedy smoke (needs transformers)
```

## End-to-end test results (2026-12-19, mradermacher GGUF sources)

Both community GGUFs of the model were run through the tool and rebuilt:

| source | pack size | bits/w | codes-exact | rebuild loads | model talks |
|---|---:|---:|---|---|---|
| f16.gguf (3.79 GB) | 463,087,212 B | 1.962 | 440/440 | YES (exit 0) | **word salad** |
| Q4_K_M.gguf (1.34 GB) | 463,782,921 B | 1.965 | 440/440 | YES (exit 0) | **word salad** |

- **The bridge works mechanically end-to-end**: pack -> rebuilt GGUF ->
  llama-completion loads all 440 tensors with exact shapes/dtypes and generates.
- **The chat test is honest**: both rebuilt models produce fluent-token word
  salad. Root cause is the hybrid's 4-bit per-tensor uniform quantization
  (rel-L2 0.41-1.36 per family; the GGUF's FUSED expert tensors make it
  worse - one 16-level grid spans all 32 experts of a layer). The stock
  GGUFs chat coherently through the same binary, so it is the codec stage,
  not the bridge.
- **The two packs are nearly identical in size (~463 MB)**: the hybrid
  re-encodes at its own fixed 4-bit grid regardless of the input's
  precision. "The Q4 should be ~120 MB" would require encoding the Q4's own
  block structure losslessly - a different (future) codec, not this one.
- The v2 LOSSLESS path (`codec_lossless.py`, byte-exact) is the
  quality-preserving alternative; its chat was verified previously.

## llama.cpp bridge (the compatibility layer)

MORPH tables are not a llama.cpp tensor type (that is the phase-2 fork work,
outlined in `llama.cpp/MORPH_PATCH.md`). The bridge that exists TODAY needs no
C++ changes and makes the pack the single source of truth:

```
GGUF checkpoint (F16 or Q4_K_M, e.g. mradermacher community quants)
   |-- gguf_store.py      dequantize-on-demand -> BF16 -> hybrid codec
   v
hybrid.pack  (520.7 MB for this model, codes-exact 2,672/2,672)
   |-- pack_to_gguf.py    every weight decoded FROM THE PACK;
   |                      metadata copied from the template GGUF
   v
rebuilt GGUF (q8_0 ~2.0 GB or f16)  ->  llama-completion / llama-cli
```

- `gguf_store.py` — RawSafeStore-compatible adapter over any `.gguf`
  (F16/Q4_K/Q8_0/... dequantized via gguf-py, then F32 -> BF16
  round-to-nearest-even). The codec treats GGUF names as canonical tensor
  keys; `family_of_gguf` keeps the honest per-family byte report.
- `pack_to_gguf.py` — streams each tensor out of `hybrid.pack` (segment-aware
  decode, no intermediate files, bounded RAM) and writes a stock GGUF that
  stock llama.cpp runs. Disk cost = pack + output GGUF only.
- Verified on a synthetic mixed-dtype qwen35moe GGUF: encode -> codes-exact
  verify -> rebuild -> the rebuilt tensors equal the decoded 4-bit grid
  exactly at output precision (see `scripts/test_gguf_pipeline.py` in the
  run logs).

## Audit of the pre-rework commits (`5bd1392`, `f97f9aa`)

- `5bd1392`: routed experts (48.0% of bytes) through the **lossy** MXFP4/RAW4
  codec; **52.0% left raw**. Fast bucketed kernel orphaned; README titled the
  path "Lossless MXFP4". It was not lossless (bit-exact only vs the
  already-quantized tensors).
- `f97f9aa` ("Phase 2"): whole-model coverage but at **3-bit/4-bit codebooks
  (MXFP3/MXFP4)** → 0.816 GB (21.6%). This is the "3 bit" build: full
  coverage, but quantized — "bit-exact" still meant exact reconstruction of
  the coded values, not of the BF16 checkpoint.
- The v2 rework replaced both phases with no quantization anywhere and
  byte-exactness; v3 (this commit) reintroduces quantization **by explicit
  design** — the hybrid the project spec asked for — with the same honesty
  about what "exact" means.

## Base engine: llama.cpp

llama.cpp is the base engine. Verified in the fresh upstream clone (master
@`79513e8`, 2026-12-19): **upstream supports `Qwen3_5MoeForCausalLM`
end-to-end** — converter registration `conversion/qwen.py:887`, runtime
arch `qwen35moe` (`src/llama-arch.cpp:47`), graph `src/models/qwen35moe.cpp`
(GDN `attn_qkv`/`attn_gate`/`ssm_*` tensors, hybrid layer pattern, MoE +
shared expert, tied embeddings). Note: in current master the interactive
binary is `llama-completion` (the old `llama-cli`). So the known-working
baseline is: stock GGUF (e.g. a community quant) -> stock `llama-completion`,
and the MORPH path adds `gguf_store.py` in front and `pack_to_gguf.py`
behind the pack.

`llama.cpp/` in this repo is our fork (upstream master + MORPH delta — see
`llama.cpp/MORPH_PATCH.md`): the fork adds `tools_morph/morph_to_safetensors.py`,
which regenerates the HF model directory **purely from the MORPH lossless
pack**, making the pack the single source of truth:

checkpoint → `lossless.pack` → HF dir (from pack alone) → stock GGUF
converter → `llama-cli`. Phase 2 (native in-engine MORPH tables: a
`GGML_TYPE_MORPH` type + decode-at-load hook, then fused kernels) is
outlined in `llama.cpp/MORPH_PATCH.md`.
