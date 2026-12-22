"""Positional encoder: weight value → table keys + occurrences."""

from __future__ import annotations

from typing import List, Tuple, Optional
import numpy as np
from decimal import Decimal, getcontext, ROUND_HALF_EVEN

from .tables import MorphTableCollection, Coord

getcontext().prec = 28


def _make_key(digit: int, place: int) -> str:
    """Construct the canonical table key for a digit at a place."""
    if place < 0:
        raise ValueError("place must be >= 0")
    abs_d = abs(digit)
    if place == 0:
        key = str(abs_d)
    else:
        key = "0" * place + str(abs_d)
    if digit < 0:
        key = "-" + key
    return key


def encode_value(
    value: float,
    max_frac_places: int = 8,
) -> List[Tuple[str, bool]]:
    """
    Encode a single scalar into a list of (table_key, is_marker) contributions.

    For ordinary floats:
    - one-digit integer (or zero) uses the one-digit reconstruction rule
    - two-digit integer emits the structural marker "11" plus tens and units digits
    """
    if value == 0.0 or value == -0.0:
        return []

    d = Decimal(str(value))
    sign = -1 if d < 0 else 1
    d = abs(d)

    int_part = int(d.to_integral_value(rounding=ROUND_HALF_EVEN))
    frac = d - Decimal(int_part)

    contributions: List[Tuple[str, bool]] = []

    if int_part >= 100:
        raise ValueError(
            f"Phase 1 does not support three-or-more digit integers (got {int_part})"
        )

    if int_part >= 10:
        # Two-digit path
        contributions.append(("11", True))
        tens = int_part // 10
        units = int_part % 10
        # Tens at ordinary place 0
        if tens != 0:
            contributions.append((_make_key(sign * tens, 0), False))
        # Units under distinct key "uN" (Phase 1 concrete form of second integer position)
        u_key = f"u{units}"
        if sign < 0:
            u_key = "-" + u_key
        contributions.append((u_key, False))
    else:
        # One-digit (or zero) integer
        if int_part != 0:
            contributions.append((_make_key(sign * int_part, 0), False))

    # Fractional digits
    remaining = frac
    for place in range(1, max_frac_places + 1):
        remaining *= 10
        digit = int(remaining.to_integral_value(rounding=ROUND_HALF_EVEN))
        remaining -= Decimal(digit)
        if digit != 0:
            d_signed = digit * sign if int_part == 0 else digit
            key = _make_key(d_signed, place)
            contributions.append((key, False))

    return contributions


def encode_value_explicit(
    value: float,
    integer_digits: Optional[int] = None,
    max_frac_places: int = 8,
) -> List[Tuple[str, bool]]:
    """
    Encode with optional forced integer width.
    integer_digits=2 forces the two-digit marker even when value < 10
    (needed for the required test case "05").
    """
    if integer_digits is None or integer_digits == 1:
        return encode_value(value, max_frac_places=max_frac_places)

    if integer_digits != 2:
        raise ValueError("Phase 1 only supports integer_digits 1 or 2")

    sign = -1 if value < 0 else 1
    abs_v = abs(value)
    int_part = int(abs_v)
    if int_part >= 100:
        raise ValueError("three-digit not supported")

    contribs: List[Tuple[str, bool]] = [("11", True)]
    tens = int_part // 10
    units = int_part % 10

    # Always emit tens (even if 0) and units under "uN"
    t_key = _make_key(sign * tens, 0) if tens != 0 else ("0" if sign > 0 else "-0")
    # For tens=0 we still want a table entry so that the width is known
    if tens == 0:
        t_key = "0" if sign > 0 else "-0"
    contribs.append((t_key, False))

    u_key = f"u{units}"
    if sign < 0:
        u_key = "-" + u_key
    contribs.append((u_key, False))

    # Fractional
    d = Decimal(str(abs_v))
    frac = d - Decimal(int_part)
    remaining = frac
    for place in range(1, max_frac_places + 1):
        remaining *= 10
        digit = int(remaining)
        remaining -= Decimal(digit)
        if digit != 0:
            key = _make_key(digit * sign if int_part == 0 else digit, place)
            contribs.append((key, False))

    return contribs


def encode_tensor(
    collection: MorphTableCollection,
    tensor_id: str,
    array: np.ndarray,
    max_frac_places: int = 8,
) -> MorphTableCollection:
    """Encode an entire NumPy array into the unified table collection."""
    if array.ndim == 0:
        array = array.reshape(1)

    collection.register_tensor(tensor_id, shape=array.shape, dtype=str(array.dtype))

    it = np.nditer(array, flags=["multi_index"])
    for val in it:
        coord: Coord = it.multi_index
        v = float(val)
        contribs = encode_value(v, max_frac_places=max_frac_places)
        for key, is_marker in contribs:
            table = collection.get_or_create_table(key)
            table.add_occurrence(tensor_id, coord)
            collection.record_usage(tensor_id, key)

    return collection
