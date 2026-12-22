"""MORPH Phase 1 — Positional table representation (frozen design)."""

from .tables import TableId, Table, OccurrenceList, MorphTableCollection, TensorMeta
from .encoder import encode_value, encode_tensor
from .reconstruction import reconstruct_value, reconstruct_tensor
from .errors import (
    MorphError, UnsupportedPrecisionError, UnsupportedFormatError,
    SerializationError, InventoryError,
)
from .model_layer import (
    TensorDescriptor, ScaleDescriptor, ZeroPointDescriptor,
    AuxiliaryAsset, UnsupportedComponent, ModelInventory,
    NumpyArrayAdapter, encode_inventory,
)
from .serialize import dumps, loads, dump, load, collection_to_dict, collection_from_dict
from .native import (
    NativePayload, NativeStore, ScaleAssociation,
    pack_numpy, pack_int4, unpack_int4, SUPPORTED_DTYPES,
)

__version__ = "0.4.0-phase1"
__all__ = [
    "TableId", "Table", "OccurrenceList", "MorphTableCollection", "TensorMeta",
    "encode_value", "encode_tensor", "reconstruct_value", "reconstruct_tensor",
    "MorphError", "UnsupportedPrecisionError", "UnsupportedFormatError",
    "SerializationError", "InventoryError",
    "TensorDescriptor", "ScaleDescriptor", "ZeroPointDescriptor",
    "AuxiliaryAsset", "UnsupportedComponent", "ModelInventory",
    "NumpyArrayAdapter", "encode_inventory",
    "dumps", "loads", "dump", "load", "collection_to_dict", "collection_from_dict",
    "NativePayload", "NativeStore", "ScaleAssociation",
    "pack_numpy", "pack_int4", "unpack_int4", "SUPPORTED_DTYPES",
]
