#!/usr/bin/env python3
"""Synthetic test for the native codec: for EVERY GGML type used by the real
model, build a fake tensor, encode with codec_native, verify byte-exact,
rebuild the GGUF, and compare the rebuilt file to the original structurally
and byte-for-byte per tensor."""
import os
import subprocess
import sys

import numpy as np
import gguf

TOOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOL)
TEST = os.environ.get("MORPH_TEST_DIR", "/tmp/native_test")
os.makedirs(TEST, exist_ok=True)
RNG = np.random.default_rng(11)


def make_gguf(path):
    w = gguf.GGUFWriter(path, "qwen35moe")
    w.add_key_value("general.file_type", gguf.LlamaFileType.MOSTLY_Q4_K_M,
                    gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen35moe.block_count", 1, gguf.GGUFValueType.UINT32)
    w.add_key_value("tokenizer.ggml.tokens", ["<a>", "b"],
                    gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.STRING)

    specs = {}
    # F32 1-D (norm-like)
    specs["output_norm.weight"] = (gguf.GGMLQuantizationType.F32,
                                   RNG.standard_normal(2048).astype(np.float32))
    # F16 2-D (attention-like)
    f16 = RNG.standard_normal((64, 2048)).astype(np.float16)
    specs["blk.0.attn_output.weight"] = (gguf.GGMLQuantizationType.F16, f16)
    # Q8_0 2-D: RANDOM block bytes (semantic nonsense, valid roundtrip target)
    q8 = RNG.integers(0, 256, size=(64, 2048 // 32 * 34), dtype=np.uint8)
    specs["blk.0.attn_v.weight"] = (gguf.GGMLQuantizationType.Q8_0, q8)
    # Q4_K 3-D expert-style (odd nblocks edge: 3 rows of 1 block)
    q4 = RNG.integers(0, 256, size=(3, 1, 144), dtype=np.uint8)
    specs["blk.0.ffn_gate_exps.weight"] = (gguf.GGMLQuantizationType.Q4_K, q4)
    # Q5_0 2-D
    q5 = RNG.integers(0, 256, size=(64, 2048 // 32 * 22), dtype=np.uint8)
    specs["blk.0.attn_k.weight"] = (gguf.GGMLQuantizationType.Q5_0, q5)
    # Q6_K 2-D
    q6 = RNG.integers(0, 256, size=(64, 2048 // 256 * 210), dtype=np.uint8)
    specs["blk.0.attn_qkv.weight"] = (gguf.GGMLQuantizationType.Q6_K, q6)

    # keep raw ORIGINAL bytes for comparison
    originals = {}
    for name, (qtype, arr) in specs.items():
        if qtype == gguf.GGMLQuantizationType.F32:
            data = arr.astype(np.float32)
            w.add_tensor(name, data, raw_dtype=qtype)
            originals[name] = data.tobytes()
        elif qtype == gguf.GGMLQuantizationType.F16:
            w.add_tensor(name, arr, raw_dtype=qtype)
            originals[name] = arr.tobytes()
        else:
            w.add_tensor(name, arr, raw_dtype=qtype)
            originals[name] = arr.tobytes()
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return originals


def main():
    fake = os.path.join(TEST, "fake_q4km.gguf")
    if os.path.exists(fake):
        os.remove(fake)
    originals = make_gguf(fake)
    print(f"[1] fake GGUF written: {os.path.getsize(fake):,} B, "
          f"{len(originals)} tensors")

    from codec_native import NativePack, decode_tensor_native
    pack_dir = os.path.join(TEST, "pack")
    p = NativePack(pack_dir, fake)
    p.write(log_every=1)
    p.load_index()
    res = p.verify(log_every=1)
    assert res["byte_exact"] == res["n"], f"BYTE-EXACT FAILED: {res['failed']}"
    print(f"[2] byte-exact: {res['byte_exact']}/{res['n']}")

    out = os.path.join(TEST, "rebuilt.gguf")
    if os.path.exists(out):
        os.remove(out)
    subprocess.run([sys.executable,
                   os.path.join(TOOL, "native_pack_to_gguf.py"),
                   pack_dir, fake, out], check=True)

    r0, r1 = gguf.GGUFReader(fake, "r"), gguf.GGUFReader(out, "r")
    assert len(r0.tensors) == len(r1.tensors)
    for t0, t1 in zip(r0.tensors, r1.tensors):
        assert t0.name == t1.name, (t0.name, t1.name)
        assert t0.tensor_type == t1.tensor_type, \
            (t0.name, t0.tensor_type, t1.tensor_type)
        assert list(t0.shape) == list(t1.shape), (t0.name, t0.shape, t1.shape)
        b0 = np.asarray(t0.data).tobytes()
        b1 = np.asarray(t1.data).tobytes()
        assert b0 == b1, f"{t0.name}: REBUILT DATA DIFFERS"
        assert b0 == originals[t0.name], f"{t0.name}: reader != original"
        print(f"    {t0.name:<32} {t0.tensor_type.name:<5} "
              f"ne={list(t0.shape)} data-identical")
    # metadata fields
    f0 = {f.name for f in r0.fields.values()}
    f1 = {f.name for f in r1.fields.values()}
    assert f0 == f1, (f0 ^ f1)
    for fld in r0.fields.values():
        if fld.name in ("general.architecture",) or fld.name.startswith("GGUF."):
            continue
        v0 = fld.contents()
        v1 = r1.get_field(fld.name).contents()
        if isinstance(v0, np.ndarray):
            assert np.array_equal(v0, v1), fld.name
        else:
            assert v0 == v1, (fld.name, v0, v1)
    print(f"[3] metadata: all {len(f0)} fields identical (incl. file_type="
          f"{r1.get_field('general.file_type').contents()})")
    print("[4] NATIVE CODEC: BYTE-EXACT ROUNDTRIP + EXACT REBUILD — ALL OK")


if __name__ == "__main__":
    main()
