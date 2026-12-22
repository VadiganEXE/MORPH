"""Encode numeric values into positional tables (frozen DESIGN.md rules)."""

from __future__ import annotations

from typing import List, Tuple, Optional
from decimal import Decimal, getcontext, ROUND_DOWN
import numpy as np

from .tables import MorphTableCollection, Coord

getcontext().prec = 50


def _extract_digits(
    value: float,
    max_frac_places: int = 12,
) -> Tuple[List[int], List[int], int]:
    """Return (integer_digits_msb_first, fractional_digits, sign)."""
    if value == 0.0 or value == -0.0:
        return [0], [], 1

    d = Decimal(str(value))
    sign = -1 if d < 0 else 1
    d = abs(d)

    int_part = int(d.to_integral_value(rounding=ROUND_DOWN))
    frac = d - Decimal(int_part)

    if int_part >= 100:
        raise ValueError(f"Phase 1 supports at most two integer digits (got {int_part})")

    if int_part >= 10:
        integer_digits = [int_part // 10, int_part % 10]
    else:
        integer_digits = [int_part]

    fractional_digits: List[int] = []
    remaining = frac
    for _ in range(max_frac_places):
        remaining *= 10
        digit = int(remaining.to_integral_value(rounding=ROUND_DOWN))
        remaining -= Decimal(digit)
        fractional_digits.append(digit)
        if remaining == 0:
            break

    while fractional_digits and fractional_digits[-1] == 0:
        fractional_digits.pop()

    return integer_digits, fractional_digits, sign


def encode_value(
    collection: MorphTableCollection,
    tensor_id: str,
    coord: Coord,
    value: float,
    max_frac_places: int = 12,
    force_two_digit: bool = False,
) -> None:
    """
    Encode one scalar.

    - Table ID carries digit + place.
    - Two-digit integer → place-0 tens + place-1 units with payload "11".
    - One-digit integer → place-0 only.
    - force_two_digit emits two-digit form even when |value| < 10.
    - Fractional digits at place 2, 3, ... (always non-negative).
    - Pure zero emits nothing.
    - Sign only on the leading integer digit (place 0).
    """
    if value == 0.0 or value == -0.0:
        return

    integer_digits, fractional_digits, sign = _extract_digits(value, max_frac_places)

    if force_two_digit and len(integer_digits) == 1:
        integer_digits = [0, integer_digits[0]]

    if len(integer_digits) == 2:
        tens, units = integer_digits
        if tens == 0:
            t0 = collection.table_for(0, 0)
        else:
            digit0 = -tens if sign < 0 else tens
            t0 = collection.table_for(digit0, 0)
        t0.add_occurrence(tensor_id, coord, payload=None)
        collection.record_usage(tensor_id, t0.tid.key)

        t1 = collection.table_for(units, 1)
        t1.add_occurrence(tensor_id, coord, payload="11")
        collection.record_usage(tensor_id, t1.tid.key)

        if sign < 0 and tens == 0:
            pass  # sign recovered via reconstruction conventions / neg payload if needed
    else:
        d0 = integer_digits[0]
        if d0 != 0:
            digit0 = -d0 if sign < 0 else d0
            t0 = collection.table_for(digit0, 0)
            t0.add_occurrence(tensor_id, coord, payload=None)
            collection.record_usage(tensor_id, t0.tid.key)
        elif sign < 0 and fractional_digits:
            t0 = collection.table_for(0, 0)
            t0.add_occurrence(tensor_id, coord, payload="neg")
            collection.record_usage(tensor_id, t0.tid.key)

    for i, digit in enumerate(fractional_digits):
        if digit == 0:
            continue
        place = 2 + i
        t = collection.table_for(digit, place)
        t.add_occurrence(tensor_id, coord, payload=None)
        collection.record_usage(tensor_id, t.tid.key)


def encode_tensor(
    collection: MorphTableCollection,
    tensor_id: str,
    array: np.ndarray,
    max_frac_places: int = 12,
) -> MorphTableCollection:
    if array.ndim == 0:
        array = array.reshape(1)
    collection.register_tensor(tensor_id, shape=array.shape, dtype=str(array.dtype))
    it = np.nditer(array, flags=["multi_index"])
    for val in it:
        encode_value(collection, tensor_id, it.multi_index, float(val), max_frac_places=max_frac_places)
    return collection
