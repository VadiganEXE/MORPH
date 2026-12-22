"""Path A — full reconstruction from the table collection."""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional
import numpy as np

from .tables import MorphTableCollection, Coord


def _collect_contributions(
    collection: MorphTableCollection,
    tensor_id: str,
    coord: Coord,
) -> Dict:
    """Gather all table contributions that claim this coordinate."""
    result = {
        "has_marker": False,
        "place0_digits": [],   # ordinary place-0 (tens or one-digit)
        "units_digit": None,   # from "uN" keys (place == -2)
        "frac": {},            # place -> digit
    }
    for key, table in collection.tables.items():
        ol = table.occurrences.get(tensor_id)
        if ol is None:
            continue
        if coord not in ol.coords:
            continue
        tid = table.tid
        if tid.is_marker:
            result["has_marker"] = True
        elif tid.place == 0:
            result["place0_digits"].append(tid.digit)
        elif tid.place == -2:
            result["units_digit"] = tid.digit
        else:
            result["frac"][tid.place] = tid.digit
    return result


def reconstruct_value(
    collection: MorphTableCollection,
    tensor_id: str,
    coord: Coord,
) -> float:
    """Reconstruct a single weight from the tables that claim its coordinate."""
    info = _collect_contributions(collection, tensor_id, coord)

    if (not info["has_marker"]
            and not info["place0_digits"]
            and info["units_digit"] is None
            and not info["frac"]):
        return 0.0

    # Sign from any negative contribution
    sign = 1
    for d in info["place0_digits"]:
        if d < 0:
            sign = -1
            break
    if info["units_digit"] is not None and info["units_digit"] < 0:
        sign = -1
    for d in info["frac"].values():
        if d < 0:
            sign = -1
            break

    place0 = [abs(d) for d in info["place0_digits"]]
    units = abs(info["units_digit"]) if info["units_digit"] is not None else None
    frac = {p: abs(d) for p, d in info["frac"].items()}

    if info["has_marker"]:
        # Two-digit integer rule
        tens = place0[0] if place0 else 0
        if units is None:
            units = 0
        w = 10.0 * tens + float(units)
        for place, digit in sorted(frac.items()):
            w += digit * (10.0 ** -place)
        return sign * w
    else:
        # One-digit integer rule
        d0 = place0[0] if place0 else 0
        w = float(d0)
        for place, digit in sorted(frac.items()):
            w += digit * (10.0 ** -place)
        return sign * w


def reconstruct_tensor(
    collection: MorphTableCollection,
    tensor_id: str,
) -> np.ndarray:
    """Path A: fully reconstruct the original tensor from the collection."""
    meta = collection.tensor_directory[tensor_id]
    shape = meta.shape
    out = np.zeros(shape, dtype=np.float64)

    for coord in np.ndindex(shape):
        out[coord] = reconstruct_value(collection, tensor_id, coord)

    return out
