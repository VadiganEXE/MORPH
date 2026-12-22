"""MORPH Phase 1 — Positional table representation (frozen design)."""

from .tables import TableId, Table, OccurrenceList, MorphTableCollection, TensorMeta
from .encoder import encode_value, encode_tensor
from .reconstruction import reconstruct_value, reconstruct_tensor

__version__ = "0.2.0-phase1"
__all__ = [
    "TableId",
    "Table",
    "OccurrenceList",
    "MorphTableCollection",
    "TensorMeta",
    "encode_value",
    "encode_tensor",
    "reconstruct_value",
    "reconstruct_tensor",
]
