"""Model Layer + serialization tests."""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from morph import (
    MorphTableCollection,
    NumpyArrayAdapter,
    encode_inventory,
    reconstruct_tensor,
    dumps, loads,
    ModelInventory,
    TensorDescriptor,
    ScaleDescriptor,
)


def test_numpy_adapter_inventory():
    src = {"weight": np.array([[1.5, 2.5], [3.5, 4.5]]), "bias": np.array([0.5, -0.5])}
    adapter = NumpyArrayAdapter()
    assert adapter.identify(src) == "numpy_dict"
    inv = adapter.inventory(src)
    assert inv.tensor_names() == ["weight", "bias"]
    inv.validate()
    print("PASS test_numpy_adapter_inventory")


def test_encode_inventory_roundtrip():
    src = {"w": np.array([1.0, 2.5, -3.25, 15.5]), "b": np.array([0.5, -0.5])}
    inv = NumpyArrayAdapter().inventory(src)
    col = MorphTableCollection()
    encode_inventory(col, inv)
    for name, arr in src.items():
        assert np.allclose(reconstruct_tensor(col, name), arr, atol=1e-9), name
    print("PASS test_encode_inventory_roundtrip")


def test_serialize_roundtrip():
    src = {"a": np.array([5.0, 15.0, -3.5, 0.25])}
    inv = NumpyArrayAdapter().inventory(src)
    col = MorphTableCollection()
    encode_inventory(col, inv)
    col2 = loads(dumps(col))
    assert np.allclose(reconstruct_tensor(col2, "a"), src["a"], atol=1e-9)
    assert dumps(col) == dumps(col2)
    print("PASS test_serialize_roundtrip")


def test_scale_as_first_class_tensor():
    weights = np.array([1.0, 2.0, 3.0, 4.0])
    scales = np.array([0.5, 0.25])
    inv = ModelInventory(model_id="m", source_format="test")
    inv.tensors.append(TensorDescriptor(
        name="w", shape=weights.shape, dtype_or_format="float64",
        data=weights, associated_scales=["s"]))
    inv.scales.append(ScaleDescriptor(
        name="s", shape=scales.shape, dtype_or_format="float64",
        scope="per_group", governs=["w"], data=scales, group_shape=(2,)))
    inv.validate()
    col = MorphTableCollection()
    encode_inventory(col, inv)
    assert np.allclose(reconstruct_tensor(col, "w"), weights, atol=1e-9)
    assert np.allclose(reconstruct_tensor(col, "scale:s"), scales, atol=1e-9)
    print("PASS test_scale_as_first_class_tensor")


def test_shared_tables_multi_model_ownership():
    col = MorphTableCollection()
    inv1 = NumpyArrayAdapter().inventory({"x": np.array([1.5, 2.5])})
    inv2 = NumpyArrayAdapter().inventory({"y": np.array([1.5, 3.5])})
    encode_inventory(col, inv1)
    encode_inventory(col, inv2)
    assert np.allclose(reconstruct_tensor(col, "x"), [1.5, 2.5])
    assert np.allclose(reconstruct_tensor(col, "y"), [1.5, 3.5])
    print("PASS test_shared_tables_multi_model_ownership")


def run_all():
    test_numpy_adapter_inventory()
    test_encode_inventory_roundtrip()
    test_serialize_roundtrip()
    test_scale_as_first_class_tensor()
    test_shared_tables_multi_model_ownership()
    print("\n=== ALL MODEL/SERIALIZE TESTS PASSED ===")


if __name__ == "__main__":
    run_all()
