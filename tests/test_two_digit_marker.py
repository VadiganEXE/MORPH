"""Required correctness tests for the two-digit integer marker and basic values."""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from morph.tables import MorphTableCollection
from morph.encoder import encode_value, encode_value_explicit, encode_tensor
from morph.reconstruction import reconstruct_value, reconstruct_tensor


def test_basic_roundtrip():
    """Test the mandatory set: 5, 05, 15, 17, 20, 10, -3, -15."""
    cases = [
        (5.0, False),          # ordinary one-digit
        (5.0, True),           # forced two-digit → "05"
        (15.0, False),
        (17.0, False),
        (20.0, False),
        (10.0, False),
        (-3.0, False),
        (-15.0, False),
    ]

    collection = MorphTableCollection()
    # Use a 1-D tensor for simplicity
    values = [c[0] for c in cases]
    arr = np.array(values, dtype=np.float64)

    # Manual encoding so we can force the "05" case
    collection.register_tensor("test", shape=arr.shape)
    for i, (val, force_two) in enumerate(cases):
        coord = (i,)
        if force_two:
            contribs = encode_value_explicit(val, integer_digits=2)
        else:
            contribs = encode_value(val)
        print(f"value={val!r:8} force_two={force_two} → {contribs}")
        for key, is_marker in contribs:
            table = collection.get_or_create_table(key)
            table.add_occurrence("test", coord)
            collection.record_usage("test", key)

    # Reconstruct
    reconstructed = reconstruct_tensor(collection, "test")
    print("\nOriginal:     ", arr)
    print("Reconstructed:", reconstructed)

    # Checks
    assert abs(reconstructed[0] - 5.0) < 1e-9, f"5 failed: {reconstructed[0]}"
    assert abs(reconstructed[1] - 5.0) < 1e-9, f"05 failed: {reconstructed[1]}"
    assert abs(reconstructed[2] - 15.0) < 1e-9
    assert abs(reconstructed[3] - 17.0) < 1e-9
    assert abs(reconstructed[4] - 20.0) < 1e-9
    assert abs(reconstructed[5] - 10.0) < 1e-9
    assert abs(reconstructed[6] - (-3.0)) < 1e-9
    assert abs(reconstructed[7] - (-15.0)) < 1e-9

    print("\nAll required marker / basic tests passed.")
    return True


if __name__ == "__main__":
    test_basic_roundtrip()
