"""MORPH Phase 1 — Positional Compute Engine."""

from .tables import TableId, Table, MorphTableCollection, TensorMeta
from .encoder import encode_tensor, encode_value
from .reconstruction import reconstruct_tensor, reconstruct_value

__version__ = "0.1.0-phase1"
__all__ = [
    "TableId",
    "Table",
    "MorphTableCollection",
    "TensorMeta",
    "encode_tensor",
    "encode_value",
    "reconstruct_tensor",
    "reconstruct_value",
]
