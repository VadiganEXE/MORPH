"""Encoding test suite — must pass under frozen DESIGN.md rules."""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from morph.tables import MorphTableCollection, TableId
from morph.encoder import encode_value, encode_tensor
from morph.reconstruction import reconstruct_value, reconstruct_tensor


def _roundtrip_scalar(value: float, force_two_digit: bool = False) -> float:
    col = MorphTableCollection()
    col.register_tensor("t", (1,))
    encode_value(col, "t", (0,), value, force_two_digit=force_two_digit)
    return reconstruct_value(col, "t", (0,))


def test_basic_positive_negative():
    cases = [5.0, -5.0, 15.0, -15.0, 25.47, -25.47, 0.5, -0.5, 15.5, -15.5, 1.0, -1.0]
    for v in cases:
        got = _roundtrip_scalar(v)
        assert abs(got - v) < 1e-9, f"{v} → {got}"
    print("PASS test_basic_positive_negative")


def test_integer_width_distinctions():
    assert abs(_roundtrip_scalar(5.0, force_two_digit=False) - 5.0) < 1e-9
    assert abs(_roundtrip_scalar(5.0, force_two_digit=True) - 5.0) < 1e-9
    for v in [15.0, 17.0, 20.0, 10.0, -15.0, -3.0]:
        assert abs(_roundtrip_scalar(v) - v) < 1e-9, v
    print("PASS test_integer_width_distinctions")


def test_fractional_positions():
    for v in [5.0, 5.1, 5.12, 0.5, 0.05, 0.47, 25.47, 1.234567]:
        got = _roundtrip_scalar(v)
        assert abs(got - v) < 1e-8, f"{v} → {got}"
    print("PASS test_fractional_positions")


def test_zero():
    assert _roundtrip_scalar(0.0) == 0.0
    assert _roundtrip_scalar(-0.0) == 0.0
    print("PASS test_zero")


def test_marker_is_structural():
    col = MorphTableCollection()
    col.register_tensor("t", (1,))
    encode_value(col, "t", (0,), 15.0)
    found = False
    for key, table in col.tables.items():
        ol = table.occurrences.get("t")
        if ol and ol.has((0,)) and ol.payload_at((0,)) == "11":
            found = True
            assert table.tid.place == 1
    assert found
    print("PASS test_marker_is_structural")


def test_table_id_place_encoding():
    assert TableId.make(5, 0).key == "5"
    assert TableId.make(5, 1).key == "05"
    assert TableId.make(4, 2).key == "004"
    assert TableId.make(-3, 0).key == "-3"
    print("PASS test_table_id_place_encoding")


def test_tensor_roundtrip():
    rng = np.random.default_rng(42)
    arr = np.clip(rng.uniform(-50, 50, size=(4, 5)), -99.999, 99.999)
    col = MorphTableCollection()
    encode_tensor(col, "A", arr)
    out = reconstruct_tensor(col, "A")
    assert np.allclose(out, arr, atol=1e-8)
    print("PASS test_tensor_roundtrip")


def test_shared_tables_across_tensors():
    a = np.array([1.5, 2.5, 3.5])
    b = np.array([1.5, 4.5])
    col = MorphTableCollection()
    encode_tensor(col, "A", a)
    encode_tensor(col, "B", b)
    assert np.allclose(reconstruct_tensor(col, "A"), a, atol=1e-9)
    assert np.allclose(reconstruct_tensor(col, "B"), b, atol=1e-9)
    print("PASS test_shared_tables_across_tensors")


def test_sparse_and_dense():
    dense = np.arange(12, dtype=np.float64).reshape(3, 4) + 0.25
    sparse = np.zeros((5, 5))
    sparse[0, 0] = 7.5
    sparse[4, 4] = -12.25
    sparse[2, 2] = 0.5
    for name, arr in [("dense", dense), ("sparse", sparse)]:
        col = MorphTableCollection()
        encode_tensor(col, name, arr)
        assert np.allclose(reconstruct_tensor(col, name), arr, atol=1e-8)
    print("PASS test_sparse_and_dense")


def test_required_eight():
    cases = [(5.0, False), (5.0, True), (15.0, False), (17.0, False),
             (20.0, False), (10.0, False), (-3.0, False), (-15.0, False)]
    col = MorphTableCollection()
    col.register_tensor("req", (len(cases),))
    for i, (v, force) in enumerate(cases):
        encode_value(col, "req", (i,), v, force_two_digit=force)
    out = reconstruct_tensor(col, "req")
    expected = np.array([c[0] for c in cases])
    assert np.allclose(out, expected, atol=1e-9)
    print("PASS test_required_eight")


def run_all():
    test_table_id_place_encoding()
    test_basic_positive_negative()
    test_integer_width_distinctions()
    test_fractional_positions()
    test_zero()
    test_marker_is_structural()
    test_required_eight()
    test_tensor_roundtrip()
    test_shared_tables_across_tensors()
    test_sparse_and_dense()
    print("\n=== ALL ENCODING TESTS PASSED ===")


if __name__ == "__main__":
    run_all()
