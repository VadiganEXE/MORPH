"""Adaptive positional integer-tensor codec for MORPH.

Each distinct integer symbol actually present in a tensor owns one positional
set. Positions are encoded as sparse indices, row runs, packed bits, or an
exact periodic equation plus exception flips. Periodic equation templates are
deduplicated and shared across symbol tables within the tensor.

This is an exact signed-int64 symbol codec. It does not round floating-point
weights: callers must provide a reversible symbolization and preserve its
scale/format metadata separately.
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
    previous = -1
    for index in indices:
        if index <= previous:
            raise ValueError("positions must be sorted and unique")
        out += _uv(index - previous - 1)
        previous = index
    return bytes(out)


def _decode_sparse(buf: memoryview, pos: int, count: int, size: int):
    result, previous = [], -1
    for _ in range(count):
        delta, pos = _read_uv(buf, pos)
        previous += delta + 1
        if previous >= size:
            raise ValueError("position outside tensor")
        result.append(previous)
    return result, pos


def _runs(indices: Sequence[int], rows: int, cols: int) -> bytes:
    out = bytearray()
    cursor = 0
    for row in range(rows):
        row_end = (row + 1) * cols
        row_runs = []
        while cursor < len(indices) and indices[cursor] < row_end:
            col = indices[cursor] - row * cols
            if not row_runs or col != row_runs[-1][0] + row_runs[-1][1]:
                row_runs.append([col, 1])
            else:
                row_runs[-1][1] += 1
            cursor += 1
        out += _uv(len(row_runs))
        end = 0
        for start, length in row_runs:
            out += _uv(start - end) + _uv(length)
            end = start + length
    return bytes(out)


def _decode_runs(buf: memoryview, pos: int, rows: int, cols: int):
    result = []
    for row in range(rows):
        count, pos = _read_uv(buf, pos)
        end = 0
        for _ in range(count):
            gap, pos = _read_uv(buf, pos)
            length, pos = _read_uv(buf, pos)
            start = end + gap
            stop = start + length
            if length == 0 or stop > cols:
                raise ValueError("invalid row run")
            result.extend(row * cols + col for col in range(start, stop))
            end = stop
    return result, pos


def _periodic(indices: Sequence[int], rows: int, cols: int):
    """Find an exact periodic rule without scanning the full matrix per period.

    Candidate tiles are inferred from at most 2048 evenly spaced samples.
    Only the two best estimated candidates receive a full exact exception scan.
    """
    size = rows * cols
    membership = bytearray(size)
    for index in indices:
        membership[index] = 1

    sample_count = min(size, 2048)
    sample = [(k * size) // sample_count for k in range(sample_count)]
    candidates = []
    for period_rows in _PERIODS:
        if period_rows > rows:
            continue
        for period_cols in _PERIODS:
            if period_cols > cols:
                continue
            tile_size = period_rows * period_cols
            ones = [0] * tile_size
            totals = [0] * tile_size
            for index in sample:
                row, col = divmod(index, cols)
                k = (row % period_rows) * period_cols + col % period_cols
                totals[k] += 1
                ones[k] += membership[index]
            tile = [ones[k] * 2 >= totals[k] for k in range(tile_size)]
            misses = 0
            for index in sample:
                row, col = divmod(index, cols)
                predicted = tile[(row % period_rows) * period_cols +
                                 col % period_cols]
                misses += predicted != bool(membership[index])
            tile_bytes = _pack_bits(tile)
            # Estimate exception cost using the sampled mismatch rate. This
            # rejects random/low-density classes before expensive full scans.
            estimated_exceptions = (misses * size + sample_count - 1) // sample_count
            estimate = (len(_uv(period_rows)) + len(_uv(period_cols)) +
                        len(tile_bytes) + len(_uv(estimated_exceptions)) +
                        estimated_exceptions * 2)
            candidates.append((estimate, period_rows, period_cols, tile))

    best = None
    for _, period_rows, period_cols, tile in sorted(candidates)[:2]:
        exceptions = []
        for row in range(rows):
            base = row * cols
            tile_row = (row % period_rows) * period_cols
            for col in range(cols):
                index = base + col
                predicted = tile[tile_row + col % period_cols]
                if predicted != bool(membership[index]):
                    exceptions.append(index)
        tile_bytes = _pack_bits(tile)
        exception_bytes = _uv(len(exceptions)) + _sparse(exceptions)
        payload_size = (len(_uv(period_rows)) + len(_uv(period_cols)) +
                        len(tile_bytes) + len(exception_bytes))
        candidate = (payload_size, period_rows, period_cols,
                     tuple(tile), exceptions)
        if best is None or candidate[0] < best[0]:
            best = candidate
    return best


def _encode_positions(indices: Sequence[int], rows: int, cols: int,
                      rule_ids: dict[tuple[int, int, bytes], int],
                      rules: list[tuple[int, int, bytes]]) -> bytes:
    """Choose the cheapest exact positional representation."""
    size = rows * cols
    count = len(indices)
    candidates: list[tuple[int, int, bytes, object]] = []

    sparse_payload = _uv(count) + _sparse(indices)
    candidates.append((1 + len(sparse_payload), 1,
                       b"\x01" + sparse_payload, None))

    run_payload = _runs(indices, rows, cols)
    candidates.append((1 + len(run_payload), 2,
                       b"\x02" + run_payload, None))

    bitmap = bytearray(size)
    for index in indices:
        bitmap[index] = 1
    bitmap_payload = _pack_bits([bool(x) for x in bitmap])
    candidates.append((1 + len(bitmap_payload), 3,
                       b"\x03" + bitmap_payload, None))

    periodic = _periodic(indices, rows, cols)
    if periodic is not None:
        _, pr, pc, tile, exceptions = periodic
        tile_bytes = _pack_bits(tile)
        key = (pr, pc, tile_bytes)
        existing_id = rule_ids.get(key)
        proposed_id = existing_id if existing_id is not None else len(rules)
        exception_payload = _uv(len(exceptions)) + _sparse(exceptions)
        rule_definition_cost = 0
        if existing_id is None:
            rule_definition_cost = (len(_uv(pr)) + len(_uv(pc)) +
                                    len(_uv(len(tile_bytes))) + len(tile_bytes))
        record = b"\x04" + _uv(proposed_id) + exception_payload
        total_cost = 1 + len(record) + rule_definition_cost
        candidates.append((total_cost, 4, record, (key, exceptions)))

    _, selected_kind, selected_record, selected_data = min(
        candidates, key=lambda item: item[0])
    if selected_kind == 4:
        key, exceptions = selected_data
        if key not in rule_ids:
            rule_ids[key] = len(rules)
            rules.append(key)
        rule_id = rule_ids[key]
        selected_record = (b"\x04" + _uv(rule_id) + _uv(len(exceptions)) +
                           _sparse(exceptions))
    return selected_record


def encode_tensor(values: Sequence[int], rows: int, cols: int,
                  metadata: bytes = b"") -> bytes:
    """Encode row-major signed-int64 symbols; create tables only for observed values.

    The symbol tables are positional sets. A table's symbol identifies the
    integer; its positions do not store that integer again. metadata is opaque
    and preserved byte-for-byte for reversible scales/format descriptors.
    """
    if rows <= 0 or cols <= 0 or len(values) != rows * cols:
        raise ValueError("shape does not match values")
    buckets: dict[int, list[int]] = {}
    for position, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("encode_tensor accepts integer symbols only")
        _zigzag(value)
        buckets.setdefault(value, []).append(position)

    rule_ids: dict[tuple[int, int, bytes], int] = {}
    rules: list[tuple[int, int, bytes]] = []
    records = []
    for symbol in sorted(buckets):
        record = _encode_positions(buckets[symbol], rows, cols, rule_ids, rules)
        records.append((symbol, record))

    out = bytearray(MAGIC)
    out += struct.pack("<HII", VERSION, rows, cols)
    out += _uv(len(metadata)) + metadata
    out += _uv(len(rules))
    for period_rows, period_cols, tile_bytes in rules:
        out += (_uv(period_rows) + _uv(period_cols) +
                _uv(len(tile_bytes)) + tile_bytes)
    out += _uv(len(records))
    for symbol, record in records:
        out += _uv(_zigzag(symbol)) + _uv(len(record)) + record
    return bytes(out)


def decode_tensor(blob: bytes) -> tuple[list[int], int, int, bytes]:
    """Decode a positional tensor and reject overlaps, gaps, and malformed data."""
    buf = memoryview(blob)
    if len(buf) < 18 or bytes(buf[:8]) != MAGIC:
        raise ValueError("invalid MORPH positional header")
    version, rows, cols = struct.unpack_from("<HII", buf, 8)
    if version != VERSION or rows == 0 or cols == 0:
        raise ValueError("unsupported version or invalid shape")
    size = rows * cols
    pos = 18
    metadata_len, pos = _read_uv(buf, pos)
    if pos + metadata_len > len(buf):
        raise ValueError("truncated metadata")
    metadata = bytes(buf[pos:pos + metadata_len])
    pos += metadata_len

    rule_count, pos = _read_uv(buf, pos)
    rules = []
    for _ in range(rule_count):
        pr, pos = _read_uv(buf, pos)
        pc, pos = _read_uv(buf, pos)
        tile_len, pos = _read_uv(buf, pos)
        if pr not in _PERIODS or pc not in _PERIODS or pr > rows or pc > cols:
            raise ValueError("invalid positional rule dimensions")
        if tile_len != (pr * pc + 7) // 8 or pos + tile_len > len(buf):
            raise ValueError("invalid positional rule bitmap")
        tile = _unpack_bits(buf[pos:pos + tile_len], pr * pc)
        rules.append((pr, pc, tile))
        pos += tile_len

    table_count, pos = _read_uv(buf, pos)
    output = [None] * size
    previous_symbol = None
    for _ in range(table_count):
        encoded_symbol, pos = _read_uv(buf, pos)
        symbol = _unzigzag(encoded_symbol)
        if previous_symbol is not None and symbol <= previous_symbol:
            raise ValueError("symbol tables are not strictly ordered")
        previous_symbol = symbol
        record_len, pos = _read_uv(buf, pos)
        if record_len == 0 or pos + record_len > len(buf):
            raise ValueError("truncated positional table")
        record = buf[pos:pos + record_len]
        pos += record_len
        kind, cursor = record[0], 1

        if kind == 1:
            count, cursor = _read_uv(record, cursor)
            positions, cursor = _decode_sparse(record, cursor, count, size)
        elif kind == 2:
            positions, cursor = _decode_runs(record, cursor, rows, cols)
        elif kind == 3:
            bitmap_len = (size + 7) // 8
            if cursor + bitmap_len > len(record):
                raise ValueError("truncated positional bitmap")
            bits = _unpack_bits(record[cursor:cursor + bitmap_len], size)
            positions = [i for i, bit in enumerate(bits) if bit]
            cursor += bitmap_len
        elif kind == 4:
            rule_id, cursor = _read_uv(record, cursor)
            if rule_id >= len(rules):
                raise ValueError("unknown positional equation")
            exception_count, cursor = _read_uv(record, cursor)
            exceptions, cursor = _decode_sparse(record, cursor, exception_count, size)
            period_rows, period_cols, tile = rules[rule_id]
            flips = set(exceptions)
            positions = []
            for row in range(rows):
                tile_row = (row % period_rows) * period_cols
                for col in range(cols):
                    index = row * cols + col
                    predicted = tile[tile_row + col % period_cols]
                    if predicted ^ (index in flips):
                        positions.append(index)
        else:
            raise ValueError("unknown positional record type")

        if cursor != len(record):
            raise ValueError("trailing positional table bytes")
        for index in positions:
            if output[index] is not None:
                raise ValueError("overlapping symbol memberships")
            output[index] = symbol

    if pos != len(buf):
        raise ValueError("trailing tensor bytes")
    if any(value is None for value in output):
        raise ValueError("positional tables do not cover tensor")
    return [int(value) for value in output], rows, cols, metadata


def native_integer_size(values: Sequence[int], metadata: bytes = b"") -> int:
    """Uncompressed signed-int64 reference size, including opaque metadata."""
    return 8 * len(values) + len(metadata)
