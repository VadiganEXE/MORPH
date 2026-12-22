"""Acceptance: reconstruct from tables only after discarding native payloads."""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from morph.tables import MorphTableCollection
from morph.encoder import encode_tensor
from morph.reconstruction import reconstruct_tensor
from morph.native import NativeStore, pack_numpy
from morph.states import TensorState, ArtifactState


def test_int8_table_native_after_drop_payload():
    src = np.array([-99, -7, 0, 3, 99], dtype=np.int8)
    store = NativeStore()
    store.add_payload(pack_numpy("w", src, "int8"))
    assert store.reconstruct_array("w").tobytes() == src.tobytes()
    col = MorphTableCollection()
    encode_tensor(col, "w", src.astype(np.float64), verify=True)
    state = ArtifactState()
    state.set("w", TensorState.VERIFICATION, has_verification_payload=True, has_table_encoding=True)
    out = reconstruct_tensor(col, "w")
    assert np.allclose(out, src.astype(np.float64), atol=0)
    state.promote_to_table_native("w")
    del store.payloads["w"]
    state.drop_verification("w")
    assert "w" not in store.payloads
    out2 = reconstruct_tensor(col, "w")
    assert np.allclose(out2, src.astype(np.float64), atol=0)
    assert state.statuses["w"].state == TensorState.TABLE_NATIVE
    assert state.statuses["w"].has_verification_payload is False
    print("PASS test_int8_table_native_after_drop_payload")


def test_float_finite_table_native_after_drop():
    src = np.array([0.0, 1.5, -2.25, 15.5, 3.125], dtype=np.float32)
    store = NativeStore()
    store.add_payload(pack_numpy("w", src))
    col = MorphTableCollection()
    encode_tensor(col, "w", src.astype(np.float64))
    assert np.allclose(reconstruct_tensor(col, "w"), src.astype(np.float64), atol=1e-9)
    del store.payloads["w"]
    assert np.allclose(reconstruct_tensor(col, "w"), src.astype(np.float64), atol=1e-9)
    print("PASS test_float_finite_table_native_after_drop")


def test_int4_table_native_codes():
    vals = np.array([0, 1, 7, 8, 15, 2, 3, 4], dtype=np.int8)
    col = MorphTableCollection()
    encode_tensor(col, "q", vals.astype(np.float64))
    assert np.allclose(reconstruct_tensor(col, "q"), vals.astype(np.float64), atol=0)
    print("PASS test_int4_table_native_codes")


def test_artifact_state_unsupported():
    state = ArtifactState()
    state.set("fp8_w", TensorState.UNSUPPORTED, reason="FP8 table encoding not implemented")
    assert "fp8_w" in state.unsupported_ids()
    assert "fp8_w" not in state.table_native_ids()
    print("PASS test_artifact_state_unsupported")


def run_all():
    test_int8_table_native_after_drop_payload()
    test_float_finite_table_native_after_drop()
    test_int4_table_native_codes()
    test_artifact_state_unsupported()
    print("\n=== ALL TABLE-NATIVE ACCEPTANCE TESTS PASSED ===")


if __name__ == "__main__":
    run_all()
