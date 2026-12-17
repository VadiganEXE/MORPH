"""Adaptive positional integer-tensor codec for MORPH.

The stored symbols are NOT stored per element. For each symbol actually present
in the tensor, MORPH stores a positional set: a bitset, a positional equation
(periodic residue rule), or a sparse/run representation. Periodic equations are
interned globally within a tensor so identical rules are stored once.

This codec is exact for signed 64-bit integer symbols. Floating/quantized tensor
formats must first supply a reversible symbol mapping and preserve its metadata;
this module deliberately does not round floats.
"""
from __future__ import annotations

import struct
from typing import Sequence

MAGIC = b"MORPHP1\0"
VERSION = 1
_PERIODS = (1, 2, 3, 4, 6, 8, 12, 16)


def _uv(n: int) -> bytes:
    if n < 0:
        raise ValueError("negative unsigned varint")
    out = bytearray()
    while n >= 128:
        out.append((n & 127) | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def _read_uv(buf: memoryview, p: int) -> tuple[int, int]:
    value = shift = 0
    for _ in range(10):
        if p >= len(buf):
            raise ValueError("truncated varint")
        b = buf[p]
        p += 1
        value |= (b & 127) << shift
        if b < 128:
            return value, p
        shift += 7
    raise ValueError("varint overflow")


def _zigzag(n: int) -> int:
    if not -(1 << 63) <= n < (1 << 63):
        raise ValueError("symbols must fit signed int64")
    return (n << 1) ^ (n >> 63)


def _unzigzag(n: int) -> int:
    return (n >> 1) ^ -(n & 1)


def _pack_bits(bits: Sequence[bool]) -> bytes:
    out = bytearray((len(bits) + 7) // 8)
    for i, bit in enumerate(bits):
        if bit:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def _unpack_bits(buf: memoryview, count: int) -> list[bool]:
    need = (count + 7) // 8
    if len(buf) != need:
        raise ValueError("wrong bitmap length")
    if count & 7 and buf and (buf[-1] >> (count & 7)):
        raise ValueError("nonzero bitmap padding")
    return [bool(buf[i >> 3] & (1 << (i & 7))) for i in range(count)]


def _sparse(indices: Sequence[int]) -> bytes:
    out = bytearray()
    prev = -1
    for x in indices:
        if x <= prev:
            raise ValueError("positions must be sorted and unique")
        out += _uv(x - prev - 1)
        prev = x
    return bytes(out)


def _decode_sparse(buf: memoryview, p: int, count: int, size: int):
    out, prev = [], -1
    for _ in range(count):
        d, p = _read_uv(buf, p)
        prev += d + 1
        if prev >= size:
            raise ValueError("position outside tensor")
        out.append(prev)
    return out, p


def _runs(indices: Sequence[int], rows: int, cols: int) -> bytes:
    out = bytearray()
    cursor = 0
    for r in range(rows):
        end_row = (r + 1) * cols
        runs = []
        while cursor < len(indices) and indices[cursor] < end_row:
            c = indices[cursor] - r * cols
            if not runs or c != runs[-1][0] + runs[-1][1]:
                runs.append([c, 1])
            else:
                runs[-1][1] += 1
            cursor += 1
        out += _uv(len(runs))
        end = 0
        for start, length in runs:
            out += _uv(start - end) + _uv(length)
            end = start + length
    return bytes(out)


def _decode_runs(buf: memoryview, p: int, rows: int, cols: int):
    out = []
    for r in range(rows):
        n, p = _read_uv(buf, p)
        end = 0
        for _ in range(n):
            gap, p = _read_uv(buf, p)
            length, p = _read_uv(buf, p)
            start = end + gap
            stop = start + length
            if length == 0 or stop > cols:
                raise ValueError("invalid row run")
            out.extend(r * cols + c for c in range(start, stop))
            end = stop
    return out, p


def _periodic(indices: Sequence[int], rows: int, cols: int):
    """Return (period_rows, period_cols, tile_bits, exception_positions)."""
    size = rows * cols
    membership = bytearray(size)
    for i in indices:
        membership[i] = 1
    best = None
    for pr in _PERIODS:
        if pr > rows:
            continue
        for pc in _PERIODS:
            if pc > cols:
                continue
            tile_n = pr * pc
            ones = [0] * tile_n
            totals = [0] * tile_n
            for r in range(rows):
                base = r * cols
                rr = (r % pr) * pc
                for c in range(cols):
                    k = rr + (c % pc)
                    totals[k] += 1
                    ones[k] += membership[base + c]
            tile = [ones[k] * 2 >= totals[k] for k in range(tile_n)]
            exceptions = []
            for r in range(rows):
                base = r * cols
                rr = (r % pr) * pc
                for c in range(cols):
                    i = base + c
                    if tile[rr + (c % pc)] != bool(membership[i]):
                        exceptions.append(i)
            tile_bytes = _pack_bits(tile)
            exc_bytes = _uv(len(exceptions)) + _sparse(exceptions)
            payload = _uv(pr) + _uv(pc) + tile_bytes + exc_bytes
            if best is None or len(payload) < len(best[0]):
                best = (payload, pr, pc, tuple(tile), exceptions)
    return best


def _encode_positions(indices: Sequence[int], rows: int, cols: int,
                       rule_ids: dict[tuple[int, int, bytes], int],
                       rules: list[tuple[int, int, bytes]]) -> bytes:
    size = rows * cols
    n = len(indices)
    candidates: list[tuple[int, bytes]] = []
    sparse = _uv(n) + _sparse(indices)
    candidates.append((len(sparse) + 1, b"\x01" + sparse))
    run_data = _runs(indices, rows, cols)
    candidates.append((len(run_data) + 1, b"\x02" + run_data))
    bitmap = bytearray(size)
    for i in indices:
        bitmap[i] = 1
    bitmap_data = _pack_bits([bool(x) for x in bitmap])
    candidates.append((len(bitmap_data) + 1, b"\x03" + bitmap_data))

    periodic = _periodic(indices, rows, cols)
    if periodic is not None:
        _, pr, pc, tile, exceptions = periodic
        tile_data = _pack_bits(tile)
        key = (pr, pc, tile_data)
        # Rule reference plus exception list. Dictionary cost is accounted
        # once below; this local estimate deliberately includes a new rule.
        rule_id = rule_ids.get(key)
        new_rule_cost = 0 if rule_id is not None else (
            len(_uv(pr)) + len(_uv(pc)) + len(tile_data) + 2)
        ref_cost = len(_uv(rule_id if rule_id is not None else len(rules)))
        exc = _uv(len(exceptions)) + _sparse(exceptions)
        periodic_record = b"\x04" + _uv(rule_id if rule_id is not None else len(rules)) + exc
        candidates.append((1 + ref_cost + len(exc) + new_rule_cost, periodic_record))
    kind, record = min(candidates, key=lambda item: item[0])
    if kind == 4:
        periodic = _periodic(indices, rows, cols)
        _, pr, pc, tile, _ = periodic
        tile_data = _pack_bits(tile)
        key = (pr, pc, tile_data)
        if key not in rule_ids:
            rule_ids[key] = len(rules)
            rules.append(key)
        rid = rule_ids[key]
        # Rebuild with the final dictionary ID.
        _, _, _, _, exceptions = periodic
        record = b"\x04" + _uv(rid) + _uv(len(exceptions)) + _sparse(exceptions)
    return record


def encode_tensor(values: Sequence[int], rows: int, cols: int,
                  metadata: bytes = b"") -> bytes:
    """Encode a row-major signed-int64 tensor; only observed symbols get tables.

    metadata is opaque, losslessly preserved (e.g. reversible quantizer/scales).
    """
    if rows <= 0 or cols <= 0 or len(values) != rows * cols:
        raise ValueError("shape does not match values")
    buckets: dict[int, list[int]] = {}
    for pos, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("encode_tensor accepts integer symbols only")
        _zigzag(value)
        buckets.setdefault(value, []).append(pos)

    rule_ids: dict[tuple[int, int, bytes], int] = {}
    rules: list[tuple[int, int, bytes]] = []
    records = []
    for symbol in sorted(buckets):
        records.append((symbol, _encode_positions(
            buckets[symbol], rows, cols, rule_ids, rules)))

    out = bytearray(MAGIC)
    out += struct.pack("<HII", VERSION, rows, cols)
    out += _uv(len(metadata)) + metadata
    out += _uv(len(rules))
    for pr, pc, tile in rules:
        out += _uv(pr) + _uv(pc) + _uv(len(tile)) + tile
    out += _uv(len(records))
    for symbol, record in records:
        out += _uv(_zigzag(symbol)) + _uv(len(record)) + record
    return bytes(out)


def decode_tensor(blob: bytes) -> tuple[list[int], int, int, bytes]:
    buf = memoryview(blob)
    if len(buf) < 18 or bytes(buf[:8]) != MAGIC:
        raise ValueError("invalid MORPH positional header")
    version, rows, cols = struct.unpack_from("<HII", buf, 8)
    if version != VERSION or rows == 0 or cols == 0:
        raise ValueError("unsupported version or invalid shape")
    size = rows * cols
    p = 18
    meta_len, p = _read_uv(buf, p)
    if p + meta_len > len(buf):
        raise ValueError("truncated metadata")
    metadata = bytes(buf[p:p + meta_len])
    p += meta_len
    rule_count, p = _read_uv(buf, p)
    rules = []
    for _ in range(rule_count):
        pr, p = _read_uv(buf, p)
        pc, p = _read_uv(buf, p)
        n, p = _read_uv(buf, p)
        if pr not in _PERIODS or pc not in _PERIODS or pr > rows or pc > cols:
            raise ValueError("invalid positional rule")
        if n != (pr * pc + 7) // 8 or p + n > len(buf):
            raise ValueError("invalid rule bitmap length")
        tile = _unpack_bits(buf[p:p+n], pr * pc)
        rules.append((pr, pc, tile))
        p += n
    table_count, p = _read_uv(buf, p)
    output = [None] * size
    for _ in range(table_count):
        zz, p = _read_uv(buf, p)
        symbol = _unzigzag(zz)
        rec_len, p = _read_uv(buf, p)
        if p + rec_len > len(buf):
            raise ValueError("truncated positional table")
        rec = buf[p:p+rec_len]
        p += rec_len
        if not rec:
            raise ValueError("empty positional record")
        kind, q = rec[0], 1
        if kind == 1:
            count, q = _read_uv(rec, q)
            positions, q = _decode_sparse(rec, q, count, size)
        elif kind == 2:
            positions, q = _decode_runs(rec, q, rows, cols)
        elif kind == 3:
            n = (size + 7) // 8
            if q + n > len(rec):
                raise ValueError("truncated positional bitmap")
            bits = _unpack_bits(rec[q:q+n], size)
            positions = [i for i, bit in enumerate(bits) if bit]
            q += n
        elif kind == 4:
            rid, q = _read_uv(rec, q)
            if rid >= len(rules):
                raise ValueError("unknown positional rule")
            count, q = _read_uv(rec, q)
            exceptions, q = _decode_sparse(rec, q, count, size)
            pr, pc, tile = rules[rid]
            flips = set(exceptions)
            positions = []
            for r in range(rows):
                rr = (r % pr) * pc
                for c in range(cols):
                    i = r * cols + c
                    if tile[rr + c % pc] ^ (i in flips):
                        positions.append(i)
        else:
            raise ValueError("unknown positional record type")
        if q != len(rec):
            raise ValueError("trailing positional record bytes")
        for i in positions:
            if output[i] is not None:
                raise ValueError("overlapping symbol membership")
            output[i] = symbol
    if p != len(buf):
        raise ValueError("trailing tensor bytes")
    if any(value is None for value in output):
        raise ValueError("positional tables do not cover tensor")
    return [int(v) for v in output], rows, cols, metadata


def native_integer_size(values: Sequence[int], metadata: bytes = b"") -> int:
    """Reference size for signed-int64 values plus metadata."""
    return 8 * len(values) + len(metadata)
