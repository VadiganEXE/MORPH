"""Full INT8 range (-128..127) table-native after payload deletion."""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
from morph.tables import MorphTableCollection
from morph.encoder import encode_tensor
from morph.reconstruction import reconstruct_tensor
from morph.native import NativeStore, pack_numpy
from morph.states import ArtifactState


def test_full_int8_range_table_native():
    src = np.arange(-128, 128, dtype=np.int8)
    store = NativeStore()
    store.add_payload(pack_numpy("w", src, "int8"))
    assert store.reconstruct_array("w").tobytes() == src.tobytes()

    col = MorphTableCollection()
    encode_tensor(col, "w", src.astype(np.float64), verify=True)
    out = reconstruct_tensor(col, "w")
    assert np.allclose(out, src.astype(np.float64), atol=0)

    del store.payloads["w"]
    state = ArtifactState()
    state.promote_to_table_native("w")
    state.drop_verification("w")

    out2 = reconstruct_tensor(col, "w")
    assert np.allclose(out2, src.astype(np.float64), atol=0)
    assert "w" not in store.payloads
    print("PASS test_full_int8_range_table_native")
    print(f"  tables used: {len(col.tables)}")


if __name__ == "__main__":
    test_full_int8_range_table_native()
    print("\n=== FULL INT8 TABLE-NATIVE PASSED ===")
