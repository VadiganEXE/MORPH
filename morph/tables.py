"""Core table data structures — matches frozen DESIGN.md."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any

Coord = Tuple[int, ...]


@dataclass(frozen=True)
class TableId:
    key: str
    digit: int
    place: int

    def __str__(self) -> str:
        return self.key

    @staticmethod
    def make(digit: int, place: int) -> "TableId":
        if place < 0:
            raise ValueError("place must be >= 0")
        abs_d = abs(digit)
        if abs_d > 9:
            raise ValueError(f"digit must be single 0-9, got {digit}")
        if digit < 0 and place != 0:
            raise ValueError("negatives only on first integer position (place 0)")

        key = ("0" * place) + str(abs_d)
        if digit < 0:
            key = "-" + key
        return TableId(key=key, digit=digit, place=place)

    @staticmethod
    def from_key(key: str) -> "TableId":
        if key == "11":
            return TableId(key="11", digit=11, place=-1)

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
            place = len(s) - 1
            digit = 0
        else:
            digit_str = s[leading_zeros:]
            if not digit_str.isdigit() or len(digit_str) != 1:
                raise ValueError(f"Invalid table key: {key}")
            digit = int(digit_str) * sign
            place = leading_zeros

        return TableId(key=key, digit=digit, place=place)


@dataclass
class OccurrenceList:
    coords: List[Coord] = field(default_factory=list)
    payloads: List[Optional[str]] = field(default_factory=list)

    def add(self, coord: Coord, payload: Optional[str] = None) -> None:
        self.coords.append(coord)
        self.payloads.append(payload)

    def __len__(self) -> int:
        return len(self.coords)

    def has(self, coord: Coord) -> bool:
        return coord in self.coords

    def payload_at(self, coord: Coord) -> Optional[str]:
        try:
            return self.payloads[self.coords.index(coord)]
        except ValueError:
            return None


@dataclass
class Table:
    tid: TableId
    occurrences: Dict[str, OccurrenceList] = field(default_factory=dict)

    def add_occurrence(self, tensor_id: str, coord: Coord, payload: Optional[str] = None) -> None:
        if tensor_id not in self.occurrences:
            self.occurrences[tensor_id] = OccurrenceList()
        self.occurrences[tensor_id].add(coord, payload)

    def total_occurrences(self) -> int:
        return sum(len(ol) for ol in self.occurrences.values())


@dataclass
class TensorMeta:
    tensor_id: str
    shape: Tuple[int, ...]
    dtype: str = "float64"
    tables_used: List[str] = field(default_factory=list)


@dataclass
class MorphTableCollection:
    tables: Dict[str, Table] = field(default_factory=dict)
    tensor_directory: Dict[str, TensorMeta] = field(default_factory=dict)
    table_order: List[str] = field(default_factory=list)
    version: str = "phase1-0.2"

    def get_or_create_table(self, key: str) -> Table:
        if key not in self.tables:
            self.tables[key] = Table(tid=TableId.from_key(key))
            self.table_order.append(key)
        return self.tables[key]

    def table_for(self, digit: int, place: int) -> Table:
        tid = TableId.make(digit, place)
        return self.get_or_create_table(tid.key)

    def register_tensor(self, tensor_id: str, shape: Tuple[int, ...], dtype: str = "float64") -> None:
        if tensor_id not in self.tensor_directory:
            self.tensor_directory[tensor_id] = TensorMeta(
                tensor_id=tensor_id, shape=shape, dtype=dtype
            )

    def record_usage(self, tensor_id: str, key: str) -> None:
        meta = self.tensor_directory[tensor_id]
        if key not in meta.tables_used:
            meta.tables_used.append(key)

    def summary(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "num_tables": len(self.tables),
            "num_tensors": len(self.tensor_directory),
            "table_keys": list(self.table_order),
            "total_occurrences": sum(t.total_occurrences() for t in self.tables.values()),
        }
