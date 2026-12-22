"""Encode numeric values into positional tables (frozen DESIGN.md rules).

Exactness policy: declared decimal place budget. Residual after max_frac_places
or integer overflow raises UnsupportedPrecisionError — never silent truncation.
"""

from __future__ import annotations

from typing import List, Tuple
from decimal import Decimal, getcontext, ROUND_DOWN
import numpy as np

from .tables import MorphTableCollection, Coord
from .errors import UnsupportedPrecisionError

getcontext().prec = 50
MAX_INTEGER_DIGITS = 2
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
            f"integer part {int_part} exceeds Phase 1 limit of {MAX_INTEGER_DIGITS} integer digits"
        )
    integer_digits = [int_part // 10, int_part % 10] if int_part >= 10 else [int_part]
    fractional_digits = []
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
                 force_two_digit=False, verify=True):
    if value == 0.0 or value == -0.0:
        return
    integer_digits, fractional_digits, sign = _extract_digits(value, max_frac_places)
    if force_two_digit and len(integer_digits) == 1:
        integer_digits = [0, integer_digits[0]]
    if len(integer_digits) == 2:
        tens, units = integer_digits
        t0 = collection.table_for(0, 0) if tens == 0 else collection.table_for(-tens if sign < 0 else tens, 0)
        t0.add_occurrence(tensor_id, coord, payload=None)
        collection.record_usage(tensor_id, t0.tid.key)
        t1 = collection.table_for(units, 1)
        t1.add_occurrence(tensor_id, coord, payload="11")
        collection.record_usage(tensor_id, t1.tid.key)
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
    for i, digit in enumerate(fractional_digits):
        if digit == 0:
            continue
        t = collection.table_for(digit, 2 + i)
        t.add_occurrence(tensor_id, coord, payload=None)
        collection.record_usage(tensor_id, t.tid.key)
    if verify:
        idigits, fdigits, sign = _extract_digits(value, max_frac_places)
        if force_two_digit and len(idigits) == 1:
            idigits = [0, idigits[0]]
        rebuilt = Decimal(10 * idigits[0] + idigits[1]) if len(idigits) == 2 else Decimal(idigits[0])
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
