"""Core table data structures for MORPH Phase 1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any, Iterable
import json

Coord = Tuple[int, ...]


@dataclass(frozen=True)
class TableId:
    """Immutable unique identifier for a numerical component table."""

    key: str
    digit: int
    place: int
    is_marker: bool = False

    def __str__(self) -> str:
        return self.key

    @staticmethod
    def from_key(key: str) -> "TableId":
        """Parse a key such as '1', '01', '11', '-3', 'u5' into a TableId."""
        if key == "11":
            return TableId(key="11", digit=11, place=-1, is_marker=True)

        # Units-of-two-digit integer (Phase 1 concrete form of second integer position)
        if key.startswith("u") or key.startswith("-u"):
            sign = -1 if key.startswith("-") else 1
            digit_str = key.lstrip("-")[1:]  # after optional - and 'u'
            if not digit_str.isdigit():
                raise ValueError(f"Invalid units key: {key}")
            digit = int(digit_str) * sign
            # place = -2 is our internal tag for "integer units under two-digit rule"
            return TableId(key=key, digit=digit, place=-2, is_marker=False)

        sign = 1
        s = key
        if s.startswith("-"):
            sign = -1
            s = s[1:]

        leading_zeros = 0
        for ch in s:
            if ch == "0":
                leading_zeros += 1
            else:
                break

        if leading_zeros == len(s):
            digit = 0
            # "0" → place 0, "00" → place 1, "000" → place 2, ...
            place = max(0, leading_zeros - 1)
        else:
            digit_str = s[leading_zeros:]
            if not digit_str.isdigit():
                raise ValueError(f"Invalid table key: {key}")
            digit = int(digit_str) * sign
            place = leading_zeros

        return TableId(key=key, digit=digit, place=place, is_marker=False)


@dataclass
class OccurrenceList:
    """List of coordinates where a component occurs for one tensor."""

    coords: List[Coord] = field(default_factory=list)

    def add(self, coord: Coord) -> None:
        self.coords.append(coord)

    def __len__(self) -> int:
        return len(self.coords)


@dataclass
class Table:
    """A single numerical component table with its occurrences."""

    tid: TableId
    occurrences: Dict[str, OccurrenceList] = field(default_factory=dict)
    start: Optional[int] = None
    end: Optional[int] = None

    def add_occurrence(self, tensor_id: str, coord: Coord) -> None:
        if tensor_id not in self.occurrences:
            self.occurrences[tensor_id] = OccurrenceList()
        self.occurrences[tensor_id].add(coord)

    def total_occurrences(self) -> int:
        return sum(len(ol) for ol in self.occurrences.values())


@dataclass
class TensorMeta:
    """Metadata for one tensor that participates in the collection."""

    tensor_id: str
    shape: Tuple[int, ...]
    offset: int = 0
    tables_used: List[str] = field(default_factory=list)
    dtype: str = "float64"


@dataclass
class MorphTableCollection:
    """
    Unified stitched table collection.

    All tables from all tensors live here. Tables with identical
    (digit, place) identity are shared.
    """

    tables: Dict[str, Table] = field(default_factory=dict)
    tensor_directory: Dict[str, TensorMeta] = field(default_factory=dict)
    table_order: List[str] = field(default_factory=list)
    boundaries: Dict[str, Any] = field(default_factory=dict)
    version: str = "phase1-0.1"

    def get_or_create_table(self, key: str) -> Table:
        if key not in self.tables:
            tid = TableId.from_key(key)
            self.tables[key] = Table(tid=tid)
            self.table_order.append(key)
        return self.tables[key]

    def register_tensor(self, tensor_id: str, shape: Tuple[int, ...], dtype: str = "float64") -> None:
        if tensor_id not in self.tensor_directory:
            self.tensor_directory[tensor_id] = TensorMeta(
                tensor_id=tensor_id, shape=shape, dtype=dtype
            )

    def record_usage(self, tensor_id: str, table_key: str) -> None:
        meta = self.tensor_directory[tensor_id]
        if table_key not in meta.tables_used:
            meta.tables_used.append(table_key)

    def summary(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "num_tables": len(self.tables),
            "num_tensors": len(self.tensor_directory),
            "table_keys": list(self.table_order),
            "total_occurrences": sum(t.total_occurrences() for t in self.tables.values()),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serializable representation (for later binary serializer)."""
        return {
            "version": self.version,
            "tables": {
                k: {
                    "key": t.tid.key,
                    "digit": t.tid.digit,
                    "place": t.tid.place,
                    "is_marker": t.tid.is_marker,
                    "occurrences": {
                        tid: [list(c) for c in ol.coords]
                        for tid, ol in t.occurrences.items()
                    },
                }
                for k, t in self.tables.items()
            },
            "tensor_directory": {
                tid: {
                    "shape": list(m.shape),
                    "offset": m.offset,
                    "tables_used": m.tables_used,
                    "dtype": m.dtype,
                }
                for tid, m in self.tensor_directory.items()
            },
            "table_order": self.table_order,
        }
