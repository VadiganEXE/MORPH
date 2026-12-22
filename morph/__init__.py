"""MORPH Phase 1 — Positional table representation (frozen design)."""

from .tables import TableId, Table, OccurrenceList, MorphTableCollection, TensorMeta
from .encoder import encode_value, encode_tensor
from .reconstruction import reconstruct_value, reconstruct_tensor
from .errors import (
    MorphError,
    UnsupportedPrecisionError,
    UnsupportedFormatError,
    SerializationError,
    InventoryError,
)
from .model_layer import (
    TensorDescriptor,
    ScaleDescriptor,
    ZeroPointDescriptor,
    AuxiliaryAsset,
    UnsupportedComponent,
    ModelInventory,
    NumpyArrayAdapter,
    encode_inventory,
)
from .serialize import dumps, loads, dump, load, collection_to_dict, collection_from_dict

__version__ = "0.3.0-phase1"
__all__ = [
    "TableId", "Table", "OccurrenceList", "MorphTableCollection", "TensorMeta",
    "encode_value", "encode_tensor", "reconstruct_value", "reconstruct_tensor",
    "MorphError", "UnsupportedPrecisionError", "UnsupportedFormatError",
    "SerializationError", "InventoryError",
    "TensorDescriptor", "ScaleDescriptor", "ZeroPointDescriptor",
    "AuxiliaryAsset", "UnsupportedComponent", "ModelInventory",
    "NumpyArrayAdapter", "encode_inventory",
    "dumps", "loads", "dump", "load", "collection_to_dict", "collection_from_dict",
]
