"""MORPH: lossless binary positional rules for 4-bit matrix codes.

A matrix is classified in one pass into 16 coordinate buckets. Each class is
encoded using the cheapest exact binary representation among constants,
periodic residue templates plus exceptions, delta sparse positions, row runs,
and a bitmap. No JSON/hex payloads are used.
"""
from __future__ import annotations

import struct

MAGIC = b"MORPH3\0\0"
VERSION = 1


def uvarint(value: int) -> bytes:
    if value < 0:
        raise ValueError("unsigned varint cannot encode negative values")
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7f) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def read_uvarint(data: memoryview, pos: int) -> tuple[int, int]:
    value = shift = 0
    for _ in range(10):
        if pos >= len(data):
            raise ValueError("truncated varint")
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7f) << shift
        if byte < 0x80:
            return value, pos
        shift += 7
    raise ValueError("varint exceeds 64 bits")


def pack_bits(values: list[bool]) -> bytes:
    out = bytearray((len(values) + 7) // 8)
    for i, value in enumerate(values):
        if value:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def unpack_bits(data: memoryview, count: int) -> list[bool]:
    expected = (count + 7) // 8
    if len(data) != expected:
        raise ValueError("bitset byte length mismatch")
    if count & 7 and data[-1] >> (count & 7):
        raise ValueError("nonzero bitset padding")
    return [bool(data[i >> 3] & (1 << (i & 7))) for i in range(count)]


def encode_sparse(indices: list[int]) -> bytes:
    out = bytearray()
    previous = -1
    for index in indices:
        if index <= previous:
            raise ValueError("indices must be strictly increasing")
        out += uvarint(index - previous - 1)
        previous = index
    return bytes(out)


def decode_sparse(data: memoryview, pos: int, count: int, size: int) -> tuple[list[int], int]:
    result = []
    previous = -1
    for _ in range(count):
        delta, pos = read_uvarint(data, pos)
        previous += delta + 1
        if previous >= size:
            raise ValueError("sparse index outside matrix")
        result.append(previous)
    return result, pos


def encode_runs(indices: list[int], rows: int, cols: int) -> bytes:
    out = bytearray()
    cursor = 0
    for row in range(rows):
        row_start = row * cols
        row_end = row_start + cols
        row_indices = []
        while cursor < len(indices) and indices[cursor] < row_end:
            row_indices.append(indices[cursor] - row_start)
            cursor += 1
        runs = []
        for col in row_indices:
            if not runs or col != runs[-1][0] + runs[-1][1]:
                runs.append([col, 1])
            else:
                runs[-1][1] += 1
        out += uvarint(len(runs))
        end = 0
        for start, length in runs:
            out += uvarint(start - end)
            out += uvarint(length)
            end = start + length
    return bytes(out)


def decode_runs(data: memoryview, pos: int, rows: int, cols: int) -> tuple[list[int], int]:
    result = []
    for row in range(rows):
        run_count, pos = read_uvarint(data, pos)
        end = 0
        for _ in range(run_count):
            gap, pos = read_uvarint(data, pos)
            length, pos = read_uvarint(data, pos)
            start = end + gap
            stop = start + length
            if length == 0 or stop > cols:
                raise ValueError("invalid run")
            result.extend(row * cols + col for col in range(start, stop))
            end = stop
    return result, pos


def periodic_candidate(indices: list[int], rows: int, cols: int) -> tuple[bytes, int, int, bytes, bytes] | None:
    """Find a small residue tile; exceptions flip its predicted membership."""
    size = rows * cols
    membership = bytearray(size)
    for index in indices:
        membership[index] = 1
    best = None
    periods_r = [p for p in (1, 2, 4, 8, 16) if p <= rows]
    periods_c = [p for p in (1, 2, 4, 8, 16) if p <= cols]
    for pr in periods_r:
        for pc in periods_c:
            tile = [0] * (pr * pc)
            counts = [0] * (pr * pc)
            # Cheap deterministic sample rejects random-looking sets before
            # doing a full exception scan for this candidate period.
            stride = max(1, size // 512)
            # Avoid aliasing periodic residue classes (e.g. stride=40 on a
            # 4x4 repeating tile samples only one column residue).
            while stride % 2 == 0:
                stride += 1
            for index in range(0, size, stride):
                r, col = divmod(index, cols)
                k = (r % pr) * pc + (col % pc)
                counts[k] += 1
                tile[k] += membership[index]
            bits = [tile[k] * 2 >= counts[k] if counts[k] else False
                    for k in range(pr * pc)]
            sample_total = 0
            sample_misses = 0
            for index in range(0, size, stride):
                r, col = divmod(index, cols)
                predicted = bits[(r % pr) * pc + (col % pc)]
                if predicted != bool(membership[index]):
                    sample_misses += 1
                sample_total += 1
            if sample_misses > sample_total * 0.20:
                continue
            # Only promising templates pay for a full exact exception scan.
            exceptions = []
            for r in range(rows):
                base = r * cols
                for col in range(cols):
                    predicted = bits[(r % pr) * pc + (col % pc)]
                    if predicted != bool(membership[base + col]):
                        exceptions.append(base + col)
            tile_bytes = pack_bits(bits)
            exception_bytes = encode_sparse(exceptions)
            candidate = (uvarint(pr) + uvarint(pc) + tile_bytes +
                         uvarint(len(exceptions)) + exception_bytes)
            if best is None or len(candidate) < len(best[0]):
                best = (candidate, pr, pc, tile_bytes, uvarint(len(exceptions)) + exception_bytes)
    if best is None:
        return None
    return best


def encode_class(indices: list[int], rows: int, cols: int) -> bytes:
    size = rows * cols
    count = len(indices)
    if count == 0:
        return b"\x00"
    if count == size:
        return b"\x01"
    candidates: list[tuple[int, bytes]] = []
    # type 2: sparse positions
    sparse = uvarint(count) + encode_sparse(indices)
    candidates.append((len(sparse) + 1, b"\x02" + sparse))
    # type 3: per-row runs
    runs = encode_runs(indices, rows, cols)
    candidates.append((len(runs) + 1, b"\x03" + runs))
    # type 4: raw membership bitmap
    membership = bytearray(size)
    for index in indices:
        membership[index] = 1
    bitmap = pack_bits([bool(x) for x in membership])
    candidates.append((len(bitmap) + 1, b"\x04" + bitmap))
    # type 5: periodic tile and exact exception flips
    periodic = periodic_candidate(indices, rows, cols)
    if periodic is not None:
        payload, pr, pc, tile, exception_record = periodic
        candidates.append((len(payload) + 1, b"\x05" + payload))
    return min(candidates, key=lambda item: item[0])[1]


def decode_class(data: memoryview, pos: int, rows: int, cols: int) -> tuple[list[int], int]:
    size = rows * cols
    if pos >= len(data):
        raise ValueError("truncated class record")
    kind = data[pos]
    pos += 1
    if kind == 0:
        return [], pos
    if kind == 1:
        return list(range(size)), pos
    if kind == 2:
        count, pos = read_uvarint(data, pos)
        if count > size:
            raise ValueError("sparse count exceeds matrix size")
        return decode_sparse(data, pos, count, size)
    if kind == 3:
        return decode_runs(data, pos, rows, cols)
    if kind == 4:
        nbytes = (size + 7) // 8
        if pos + nbytes > len(data):
            raise ValueError("truncated bitmap")
        bits = unpack_bits(data[pos:pos+nbytes], size)
        return [i for i, bit in enumerate(bits) if bit], pos + nbytes
    if kind == 5:
        pr, pos = read_uvarint(data, pos)
        pc, pos = read_uvarint(data, pos)
        if pr not in (1, 2, 4, 8, 16) or pc not in (1, 2, 4, 8, 16) or pr > rows or pc > cols:
            raise ValueError("invalid periodic tile dimensions")
        tile_n = pr * pc
        tile_bytes = (tile_n + 7) // 8
        if pos + tile_bytes > len(data):
            raise ValueError("truncated periodic tile")
        tile = unpack_bits(data[pos:pos+tile_bytes], tile_n)
        pos += tile_bytes
        exception_count, pos = read_uvarint(data, pos)
        if exception_count > size:
            raise ValueError("too many periodic exceptions")
        exceptions, pos = decode_sparse(data, pos, exception_count, size)
        exception_set = set(exceptions)
        result = []
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                if tile[(r % pr) * pc + (c % pc)] ^ (idx in exception_set):
                    result.append(idx)
        return result, pos
    raise ValueError(f"unknown class encoding {kind}")


def encode_expert(codes: bytes, rows: int, cols: int, scales: bytes = b"") -> bytes:
    if rows <= 0 or cols <= 0 or len(codes) != rows * cols:
        raise ValueError("invalid matrix shape or code length")
    buckets: list[list[int]] = [[] for _ in range(16)]
    # Single classification pass over the source matrix.
    for index, code in enumerate(codes):
        if code > 15:
            raise ValueError("code outside 4-bit range")
        buckets[code].append(index)
    out = bytearray(struct.pack("<II", rows, cols))
    out += uvarint(len(scales)) + scales
    for bucket in buckets:
        out += encode_class(bucket, rows, cols)
    return bytes(out)


def decode_expert(record: bytes) -> tuple[bytes, bytes]:
    data = memoryview(record)
    if len(data) < 8:
        raise ValueError("truncated expert record")
    rows, cols = struct.unpack_from("<II", data, 0)
    if rows == 0 or cols == 0:
        raise ValueError("invalid matrix dimensions")
    size = rows * cols
    pos = 8
    scale_len, pos = read_uvarint(data, pos)
    if pos + scale_len > len(data):
        raise ValueError("truncated scale payload")
    scales = bytes(data[pos:pos+scale_len])
    pos += scale_len
    output = bytearray(size)
    seen = bytearray(size)
    for value in range(16):
        indices, pos = decode_class(data, pos, rows, cols)
        for index in indices:
            if seen[index]:
                raise ValueError("overlapping class memberships")
            seen[index] = 1
            output[index] = value
    if pos != len(data):
        raise ValueError("trailing expert payload")
    if not all(seen):
        raise ValueError("class memberships do not cover matrix")
    return bytes(output), scales


def encode_bundle(experts: dict[str, bytes]) -> bytes:
    out = bytearray(MAGIC)
    out += struct.pack("<HI", VERSION, len(experts))
    for name, record in experts.items():
        encoded_name = name.encode("utf-8")
        if len(encoded_name) > 65535:
            raise ValueError("expert name too long")
        out += struct.pack("<H", len(encoded_name)) + encoded_name
        out += struct.pack("<Q", len(record)) + record
    return bytes(out)


def decode_bundle(blob: bytes) -> dict[str, tuple[bytes, bytes]]:
    data = memoryview(blob)
    if len(data) < 14 or bytes(data[:8]) != MAGIC:
        raise ValueError("invalid MORPH bundle header")
    version, count = struct.unpack_from("<HI", data, 8)
    if version != VERSION:
        raise ValueError("unsupported MORPH bundle version")
    pos = 14
    result = {}
    for _ in range(count):
        if pos + 2 > len(data):
            raise ValueError("truncated expert name length")
        name_len = struct.unpack_from("<H", data, pos)[0]
        pos += 2
        if pos + name_len + 8 > len(data):
            raise ValueError("truncated expert entry")
        name = bytes(data[pos:pos+name_len]).decode("utf-8")
        pos += name_len
        record_len = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        if pos + record_len > len(data) or name in result:
            raise ValueError("invalid expert record length or duplicate name")
        result[name] = decode_expert(bytes(data[pos:pos+record_len]))
        pos += record_len
    if pos != len(data):
        raise ValueError("trailing bundle bytes")
    return result


def pack_codes(codes: bytes) -> bytes:
    out = bytearray((len(codes) + 1) // 2)
    for i, value in enumerate(codes):
        if value > 15:
            raise ValueError("code outside 4-bit range")
        out[i >> 1] |= value << (4 if i & 1 else 0)
    return bytes(out)


def unpack_codes(data: bytes, count: int) -> bytes:
    if len(data) != (count + 1) // 2:
        raise ValueError("packed code length mismatch")
    if count & 1 and data[-1] & 0xf0:
        raise ValueError("nonzero packed-code padding")
    return bytes((data[i >> 1] >> (4 if i & 1 else 0)) & 15 for i in range(count))


def baseline_size(codes: bytes, scales: bytes) -> int:
    return len(pack_codes(codes)) + len(scales)
