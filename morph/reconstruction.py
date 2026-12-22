"""Reconstruct values from positional tables (extended width grammar)."""

from __future__ import annotations

from typing import Dict, Any
import numpy as np

from .tables import MorphTableCollection, Coord


def _collect(collection: MorphTableCollection, tensor_id: str, coord: Coord) -> Dict[str, Any]:
    digits_by_place: Dict[int, int] = {}
    marker = None
    sign = 1
    int_payload_places = set()

    for key, table in collection.tables.items():
        ol = table.occurrences.get(tensor_id)
        if ol is None or not ol.has(coord):
            continue
        tid = table.tid
        payload = ol.payload_at(coord)
        if payload == "11":
            marker = "11"
        elif payload == "111":
            marker = "111"
        elif payload == "int":
            int_payload_places.add(tid.place)
        elif payload == "neg":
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
        "marker": marker,
        "sign": sign,
        "int_payload_places": int_payload_places,
    }


def reconstruct_value(collection, tensor_id, coord) -> float:
    info = _collect(collection, tensor_id, coord)
    digits = info["digits_by_place"]
    marker = info["marker"]
    sign = info["sign"]
    int_places = info["int_payload_places"]

    if not digits and marker is None:
        return 0.0

    if marker == "111" or (2 in int_places):
        h = digits.get(0, 0)
        t = digits.get(1, 0)
        u = digits.get(2, 0)
        w = 100.0 * h + 10.0 * t + float(u)
        frac_start = 3
    elif marker == "11" or (1 in digits):
        t = digits.get(0, 0)
        u = digits.get(1, 0)
        w = 10.0 * t + float(u)
        frac_start = 2
    else:
        w = float(digits.get(0, 0))
        frac_start = 2

    for place, digit in sorted(digits.items()):
        if place >= frac_start:
            frac_index = place - frac_start + 1
            w += digit * (10.0 ** -frac_index)

    return sign * w


def reconstruct_tensor(collection, tensor_id) -> np.ndarray:
    meta = collection.tensor_directory[tensor_id]
    out = np.zeros(meta.shape, dtype=np.float64)
    for coord in np.ndindex(meta.shape):
        out[coord] = reconstruct_value(collection, tensor_id, coord)
    return out
