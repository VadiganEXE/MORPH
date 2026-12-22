"""Native binary exactness and scale association tests."""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from morph.native import (
    NativePayload, NativeStore, ScaleAssociation,
    pack_numpy, pack_int4, unpack_int4,
    fp16_specials_bytes, bf16_specials_bytes, SUPPORTED_DTYPES,
)
from morph.errors import UnsupportedFormatError


def test_fp32_roundtrip_bytes():
    arr = np.array([0.0, -0.0, 1.25, -3.5, np.inf, -np.inf, np.nan], dtype=np.float32)
    payload = pack_numpy("w", arr)
    store = NativeStore()
    store.add_payload(payload)
    out = store.reconstruct_array("w")
    assert out.tobytes() == arr.tobytes()
    print("PASS test_fp32_roundtrip_bytes")


def test_fp16_roundtrip_bytes():
    arr = np.array([0.0, -0.0, 1.5, -2.0, 65504.0], dtype=np.float16)
    payload = pack_numpy("h", arr, "float16")
    store = NativeStore()
    store.add_payload(payload)
    assert store.reconstruct_array("h").tobytes() == arr.tobytes()
    print("PASS test_fp16_roundtrip_bytes")


def test_fp16_specials_bit_patterns():
    specials = fp16_specials_bytes()
    assert specials["+0"] != specials["-0"]
    store = NativeStore()
    for name, raw in specials.items():
        store.add_payload(NativePayload(tensor_id=name, format="float16", shape=(1,), data=raw))
        assert store.reconstruct_bytes(name) == raw
    print("PASS test_fp16_specials_bit_patterns")


def test_bf16_specials_bit_patterns():
    specials = bf16_specials_bytes()
    store = NativeStore()
    for name, raw in specials.items():
        store.add_payload(NativePayload(tensor_id=name, format="bfloat16", shape=(1,), data=raw))
        assert store.reconstruct_bytes(name) == raw
    print("PASS test_bf16_specials_bit_patterns")


def test_int8_roundtrip():
    arr = np.array([-128, -1, 0, 1, 127], dtype=np.int8)
    payload = pack_numpy("i8", arr, "int8")
    store = NativeStore()
    store.add_payload(payload)
    assert store.reconstruct_array("i8").tobytes() == arr.tobytes()
    print("PASS test_int8_roundtrip")


def test_int4_pack_unpack():
    vals = np.array([0, 1, 7, 8, 15, 3, 4, 5], dtype=np.int8).reshape(2, 4)
    payload = pack_int4("q", vals, nibble_order="low_first")
    store = NativeStore()
    store.add_payload(payload)
    recovered = unpack_int4(store.payloads["q"])
    assert np.array_equal(recovered, vals)
    assert store.reconstruct_bytes("q") == payload.data
    print("PASS test_int4_pack_unpack")


def test_scale_association_metadata():
    assoc = ScaleAssociation(
        association_id="w_s0", source_tensor_id="w", scale_tensor_id="scale:s",
        scale_format="float16", grouping_dimensions=(1,), group_shape=(32,),
        group_stride=(32,), zero_point_tensor_id="zp:s",
    )
    store = NativeStore()
    store.add_association(assoc)
    assert store.scale_associations["w_s0"].group_shape == (32,)
    print("PASS test_scale_association_metadata")


def test_multiple_block_sizes():
    store = NativeStore()
    for bs in (16, 32, 64, 128):
        store.add_association(ScaleAssociation(
            association_id=f"blk_{bs}", source_tensor_id="w",
            scale_tensor_id=f"s_{bs}", scale_format="float16", group_shape=(bs,),
        ))
    assert len(store.scale_associations) == 4
    print("PASS test_multiple_block_sizes")


def test_native_plus_table_dual_track():
    from morph.tables import MorphTableCollection
    from morph.encoder import encode_tensor
    from morph.reconstruction import reconstruct_tensor
    arr = np.array([1.5, 2.25, -3.0], dtype=np.float32)
    store = NativeStore()
    store.add_payload(pack_numpy("w", arr))
    assert store.reconstruct_array("w").tobytes() == arr.tobytes()
    col = MorphTableCollection()
    encode_tensor(col, "w", arr.astype(np.float64))
    assert np.allclose(reconstruct_tensor(col, "w"), arr.astype(np.float64), atol=1e-6)
    print("PASS test_native_plus_table_dual_track")


def test_unsupported_format_reported():
    assert SUPPORTED_DTYPES["float8_e4m3"]["table_encoding"] == "unsupported"
    try:
        pack_numpy("x", np.array([1.0]), format_name="float8_e4m3")
        raise AssertionError("expected UnsupportedFormatError")
    except UnsupportedFormatError:
        pass
    print("PASS test_unsupported_format_reported")


def run_all():
    test_fp32_roundtrip_bytes()
    test_fp16_roundtrip_bytes()
    test_fp16_specials_bit_patterns()
    test_bf16_specials_bit_patterns()
    test_int8_roundtrip()
    test_int4_pack_unpack()
    test_scale_association_metadata()
    test_multiple_block_sizes()
    test_native_plus_table_dual_track()
    test_unsupported_format_reported()
    print("\n=== ALL NATIVE TESTS PASSED ===")


if __name__ == "__main__":
    run_all()
