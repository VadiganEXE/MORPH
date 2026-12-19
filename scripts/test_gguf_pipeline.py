#!/usr/bin/env python3
"""Synthetic end-to-end test: GGUF -> hybrid pack -> GGUF rebuild.

Creates a tiny fake qwen35moe GGUF (mixed F16/Q4_K tensors), runs it
through codec_hybrid.HybridPack via GGUFStore, verifies codes-exact,
then rebuilds a GGUF from the pack with pack_to_gguf.py and checks the
reconstructed tensors against the expected dequantized values.
"""
import json
import os
import subprocess
import sys

import numpy as np
import gguf

TOOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOL)
TEST = os.environ.get("MORPH_TEST_DIR", "/tmp/morph_test")
os.makedirs(TEST, exist_ok=True)

rng = np.random.default_rng(7)


def make_fake_gguf(path):
    w = gguf.GGUFWriter(path, "qwen35moe")
    w.add_key_value("general.file_type", gguf.LlamaFileType.MOSTLY_F16,
                    gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen35moe.block_count", 1, gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen35moe.embedding_length", 64, gguf.GGUFValueType.UINT32)
    w.add_key_value("tokenizer.ggml.tokens", ["<a>", "b"],
                    gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.STRING)

    tensors = {}
    t1 = rng.standard_normal((64, 32)).astype(np.float32)
    tensors["token_embd.weight"] = ("f32", t1, t1.astype(np.float16))
    t2 = rng.standard_normal((32, 96)).astype(np.float32)
    tensors["blk.0.attn_qkv.weight"] = ("f16", t2, t2.astype(np.float16))
    # Q8_K-style quantized input (pip gguf implements Q8_0 encode+decode;
    # the real mradermacher Q4_K_M GGUF only needs DEcode, which is supported)
    t3 = rng.standard_normal((4, 512)).astype(np.float32)
    q3 = gguf.quantize(t3, gguf.GGMLQuantizationType.Q8_0)
    tensors["blk.0.ffn_gate_exps.weight"] = ("q80", t3, q3)
    t4 = rng.standard_normal((32,)).astype(np.float32)
    tensors["blk.0.ssm_dt.weight"] = ("f16", t4, t4.astype(np.float16))

    for name, (kind, f32, data) in tensors.items():
        if kind == "q80":
            w.add_tensor(name, data, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            w.add_tensor(name, data, raw_dtype=gguf.GGMLQuantizationType.F16)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return tensors


def main():
    fake = os.path.join(TEST, "fake.gguf")
    if os.path.exists(fake):
        os.remove(fake)
    tensors = make_fake_gguf(fake)
    print(f"[1] fake gguf written: {os.path.getsize(fake):,} B, "
          f"{len(tensors)} tensors")

    # expected BF16-bytes view of each tensor (what GGUFStore should produce)
    from gguf_store import GGUFStore, f32_to_bf16_bytes
    st = GGUFStore(fake)
    print(f"[2] GGUFStore keys: {st.keys}")
    exp = {}
    for k in st.keys:
        raw = st.raw_view(k)
        n = len(raw) // 2
        assert n == st.meta[k][2], (k, n, st.meta[k][2])
        # decode bf16 back to f32 for value comparison
        u16 = np.frombuffer(raw, dtype=np.uint16)
        f = (u16.astype(np.uint32) << 16).view(np.float32)
        exp[k] = (f, st.shape(k))
        print(f"    {k:<32} shape={st.shape(k)} n={n} family={st.family(k)}")

    # ---- run through the tool (hybrid encode) ----
    pack_dir = os.path.join(TEST, "pack")
    from codec_hybrid import HybridPack
    p = HybridPack(pack_dir, fake, bits=4)
    p.write(log_every=1)
    summary = json.load(open(os.path.join(pack_dir, "summary.json")))
    print(f"[3] pack written: {summary['total_packed_bytes']:,} B "
          f"({summary['bits_per_weight']:.3f} bits/w), "
          f"cap={summary['under_cap']}")
    p.load_index()
    res = p.verify(log_every=1)
    assert res["ok"] == res["n"], f"verify failed: {res['bad']}"
    print(f"[4] codes-exact verify: {res['ok']}/{res['n']}")

    # ---- rebuild GGUF from the pack ----
    out_f16 = os.path.join(TEST, "rebuilt_f16.gguf")
    subprocess.run([sys.executable, os.path.join(TOOL, "pack_to_gguf.py"),
                    pack_dir, fake, out_f16, "--outtype", "f16"], check=True)

    r = gguf.GGUFReader(out_f16, "r")
    print(f"[5] rebuilt gguf: {len(r.tensors)} tensors")
    assert {t.name for t in r.tensors} == set(exp)
    for t in r.tensors:
        ef, shape = exp[t.name]          # ef = flat f32 (BF16-decoded), shape
        got = gguf.dequantize(t.data, t.tensor_type).astype(np.float32)
        assert tuple(got.shape) == tuple(shape), (t.name, got.shape, shape)
        # the hybrid is 4-bit lossy: dequantized values must lie on the
        # recorded uniform grid; check against a re-quantized reference
        from codec_hybrid import quantize_uniform, dequant_uniform
        bf16_bytes = f32_to_bf16_bytes(ef)
        codes_ref, lo, sc = quantize_uniform(bf16_bytes, 4)
        ref = dequant_uniform(codes_ref, lo, sc)
        # exact contract: rebuilt tensor == decoded grid values at the
        # output precision (F16 cast rounds identically on both sides)
        same = np.array_equal(got.ravel().astype(np.float16),
                              ref.ravel().astype(np.float16))
        err = float(np.abs(got.ravel().astype(np.float32) - ref.ravel()).max())
        print(f"    {t.name:<32} type={t.tensor_type.name:<6} "
              f"f16-exact={same} max|got-ref|={err:.2e}")
        assert same, t.name
    print("[6] REBUILD MATCHES CODES-EXACT REFERENCE  —  ALL OK")


if __name__ == "__main__":
    main()
