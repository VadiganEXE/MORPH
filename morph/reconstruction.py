"""Reconstruct values from positional tables (positional arithmetic)."""

from __future__ import annotations

from typing import Dict, Any
import numpy as np

from .tables import MorphTableCollection, Coord


def _collect(collection: MorphTableCollection, tensor_id: str, coord: Coord) -> Dict[str, Any]:
    digits_by_place: Dict[int, int] = {}
    has_marker = False
    sign = 1

    for key, table in collection.tables.items():
        ol = table.occurrences.get(tensor_id)
        if ol is None or not ol.has(coord):
            continue
        tid = table.tid
        payload = ol.payload_at(coord)

        if payload == "11":
            has_marker = True
        if payload == "neg":
            sign = -1

        if tid.place < 0:
            continue

        digit = tid.digit
        if digit < 0:
            sign = -1
            digit = abs(digit)

        digits_by_place[tid.place] = digit

    return {
        "digits_by_place": digits_by_place,
        "has_marker": has_marker,
        "sign": sign,
    }


def reconstruct_value(
    collection: MorphTableCollection,
    tensor_id: str,
    coord: Coord,
) -> float:
    info = _collect(collection, tensor_id, coord)
    digits = info["digits_by_place"]
    has_marker = info["has_marker"]
    sign = info["sign"]

    if not digits and not has_marker:
        return 0.0

    two_digit = has_marker or (1 in digits)

    if two_digit:
        tens = digits.get(0, 0)
        units = digits.get(1, 0)
        w = 10.0 * tens + float(units)
    else:
        w = float(digits.get(0, 0))

    for place, digit in sorted(digits.items()):
        if place >= 2:
            frac_index = place - 1
            w += digit * (10.0 ** -frac_index)

    return sign * w


def reconstruct_tensor(
    collection: MorphTableCollection,
    tensor_id: str,
) -> np.ndarray:
    meta = collection.tensor_directory[tensor_id]
    out = np.zeros(meta.shape, dtype=np.float64)
    for coord in np.ndindex(meta.shape):
        out[coord] = reconstruct_value(collection, tensor_id, coord)
    return out
