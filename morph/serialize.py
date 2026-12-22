"""Deterministic serialization / deserialization of MorphTableCollection."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from .tables import (
    MorphTableCollection,
    Table,
    TableId,
    OccurrenceList,
    TensorMeta,
)
from .errors import SerializationError

FORMAT_VERSION = "morph-serialize-1.0"


def collection_to_dict(collection: MorphTableCollection) -> Dict[str, Any]:
    tables_out = {}
    for key, table in collection.tables.items():
        occ = {}
        for tid, ol in table.occurrences.items():
            occ[tid] = {
                "coords": [list(c) for c in ol.coords],
                "payloads": list(ol.payloads),
            }
        tables_out[key] = {
            "key": table.tid.key,
            "digit": table.tid.digit,
            "place": table.tid.place,
            "occurrences": occ,
        }

    tensors_out = {}
    for tid, meta in collection.tensor_directory.items():
        tensors_out[tid] = {
            "shape": list(meta.shape),
            "dtype": meta.dtype,
            "tables_used": list(meta.tables_used),
        }

    return {
        "format_version": FORMAT_VERSION,
        "version": collection.version,
        "table_order": list(collection.table_order),
        "tables": tables_out,
        "tensor_directory": tensors_out,
    }


def collection_from_dict(data: Dict[str, Any]) -> MorphTableCollection:
    if data.get("format_version") != FORMAT_VERSION:
        raise SerializationError(
            f"unsupported format_version {data.get('format_version')!r}; "
            f"expected {FORMAT_VERSION!r}"
        )

    col = MorphTableCollection()
    col.version = data.get("version", "phase1-0.2")
    col.table_order = list(data.get("table_order", []))

    for key, td in data.get("tables", {}).items():
        tid = TableId(key=td["key"], digit=td["digit"], place=td["place"])
        table = Table(tid=tid)
        for tensor_id, occ in td.get("occurrences", {}).items():
            ol = OccurrenceList()
            coords = [tuple(c) for c in occ["coords"]]
            payloads = occ.get("payloads", [None] * len(coords))
            if len(payloads) != len(coords):
                raise SerializationError(
                    f"payloads length mismatch in table {key} tensor {tensor_id}"
                )
            ol.coords = coords
            ol.payloads = payloads
            table.occurrences[tensor_id] = ol
        col.tables[key] = table

    for tid, meta in data.get("tensor_directory", {}).items():
        col.tensor_directory[tid] = TensorMeta(
            tensor_id=tid,
            shape=tuple(meta["shape"]),
            dtype=meta.get("dtype", "float64"),
            tables_used=list(meta.get("tables_used", [])),
        )

    return col


def dumps(collection: MorphTableCollection, *, indent: Optional[int] = None) -> str:
    return json.dumps(collection_to_dict(collection), sort_keys=True, indent=indent)


def loads(s: str) -> MorphTableCollection:
    try:
        data = json.loads(s)
    except json.JSONDecodeError as e:
        raise SerializationError(f"invalid JSON: {e}") from e
    return collection_from_dict(data)


def dump(collection: MorphTableCollection, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(dumps(collection, indent=2))


def load(path: str) -> MorphTableCollection:
    with open(path, "r", encoding="utf-8") as f:
        return loads(f.read())
