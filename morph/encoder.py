"""Encode numeric values into positional tables.

Positional grammar (extended):
  width 1: place 0 = digit; no marker; frac at place 2+
  width 2: place 0 = tens, place 1 = units + payload "11"; frac at place 2+
  width 3: place 0 = hundreds, place 1 = tens + payload "111",
           place 2 = units + payload "int"; frac at place 3+
"""

from __future__ import annotations

from typing import List
from decimal import Decimal, getcontext, ROUND_DOWN
import numpy as np

from .tables import MorphTableCollection, Coord
from .errors import UnsupportedPrecisionError

getcontext().prec = 50
MAX_INTEGER_DIGITS = 3
DEFAULT_MAX_FRAC_PLACES = 12


def _extract_digits(value: float, max_frac_places: int = DEFAULT_MAX_FRAC_PLACES):
    if value == 0.0 or value == -0.0:
        return [0], [], 1
    d = Decimal(str(value))
    sign = -1 if d < 0 else 1
    d = abs(d)
    int_part = int(d.to_integral_value(rounding=ROUND_DOWN))
    frac = d - Decimal(int_part)
    if int_part >= 10 ** MAX_INTEGER_DIGITS:
        raise UnsupportedPrecisionError(
            f"integer part {int_part} exceeds limit of {MAX_INTEGER_DIGITS} integer digits"
        )
    if int_part >= 100:
        integer_digits = [int_part // 100, (int_part // 10) % 10, int_part % 10]
    elif int_part >= 10:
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
    if remaining != 0:
        raise UnsupportedPrecisionError(
            f"value {value!r} requires more than {max_frac_places} fractional places; residual={remaining}"
        )
    while fractional_digits and fractional_digits[-1] == 0:
        fractional_digits.pop()
    return integer_digits, fractional_digits, sign


def encode_value(collection, tensor_id, coord, value, max_frac_places=DEFAULT_MAX_FRAC_PLACES,
                 force_two_digit=False, force_width=0, verify=True):
    if value == 0.0 or value == -0.0:
        return
    integer_digits, fractional_digits, sign = _extract_digits(value, max_frac_places)
    if force_width == 2 and len(integer_digits) == 1:
        integer_digits = [0, integer_digits[0]]
    elif force_width == 3 and len(integer_digits) < 3:
        integer_digits = [0] * (3 - len(integer_digits)) + integer_digits
    elif force_two_digit and len(integer_digits) == 1:
        integer_digits = [0, integer_digits[0]]
    width = len(integer_digits)
    if width == 3:
        hundreds, tens, units = integer_digits
        t0 = collection.table_for(0, 0) if hundreds == 0 else collection.table_for(
            -hundreds if sign < 0 else hundreds, 0)
        t0.add_occurrence(tensor_id, coord, payload=None)
        collection.record_usage(tensor_id, t0.tid.key)
        t1 = collection.table_for(tens, 1)
        t1.add_occurrence(tensor_id, coord, payload="111")
        collection.record_usage(tensor_id, t1.tid.key)
        t2 = collection.table_for(units, 2)
        t2.add_occurrence(tensor_id, coord, payload="int")
        collection.record_usage(tensor_id, t2.tid.key)
        frac_base = 3
    elif width == 2:
        tens, units = integer_digits
        t0 = collection.table_for(0, 0) if tens == 0 else collection.table_for(
            -tens if sign < 0 else tens, 0)
        t0.add_occurrence(tensor_id, coord, payload=None)
        collection.record_usage(tensor_id, t0.tid.key)
        t1 = collection.table_for(units, 1)
        t1.add_occurrence(tensor_id, coord, payload="11")
        collection.record_usage(tensor_id, t1.tid.key)
        frac_base = 2
    else:
        d0 = integer_digits[0]
        if d0 != 0:
            t0 = collection.table_for(-d0 if sign < 0 else d0, 0)
            t0.add_occurrence(tensor_id, coord, payload=None)
            collection.record_usage(tensor_id, t0.tid.key)
        elif sign < 0 and fractional_digits:
            t0 = collection.table_for(0, 0)
            t0.add_occurrence(tensor_id, coord, payload="neg")
            collection.record_usage(tensor_id, t0.tid.key)
        frac_base = 2
    for i, digit in enumerate(fractional_digits):
        if digit == 0:
            continue
        t = collection.table_for(digit, frac_base + i)
        t.add_occurrence(tensor_id, coord, payload=None)
        collection.record_usage(tensor_id, t.tid.key)
    if verify:
        idigits, fdigits, sign = _extract_digits(value, max_frac_places)
        if force_two_digit and len(idigits) == 1:
            idigits = [0, idigits[0]]
        if force_width == 2 and len(idigits) == 1:
            idigits = [0, idigits[0]]
        if force_width == 3 and len(idigits) < 3:
            idigits = [0] * (3 - len(idigits)) + idigits
        rebuilt = Decimal(0)
        for d in idigits:
            rebuilt = rebuilt * 10 + d
        for i, d in enumerate(fdigits):
            rebuilt += Decimal(d) * (Decimal(10) ** -(i + 1))
        rebuilt *= sign
        expected = Decimal(str(value))
        if rebuilt != expected and not (expected == 0 and rebuilt == 0):
            raise UnsupportedPrecisionError(
                f"digit composition mismatch for {value!r}: digits give {rebuilt}"
            )


def encode_tensor(collection, tensor_id, array, max_frac_places=DEFAULT_MAX_FRAC_PLACES, verify=True):
    if array.ndim == 0:
        array = array.reshape(1)
    collection.register_tensor(tensor_id, shape=array.shape, dtype=str(array.dtype))
    it = np.nditer(array, flags=["multi_index"])
    for val in it:
        encode_value(collection, tensor_id, it.multi_index, float(val),
                     max_frac_places=max_frac_places, verify=verify)
    return collection
