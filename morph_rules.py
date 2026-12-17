"""Lossless positional-set encoding for 4-bit matrix codes.

Each code value owns one exact membership set over flattened matrix positions.
No numeric approximation is performed: every coordinate must occur in exactly
one class, and decoding reconstructs the original code matrix bit-for-bit.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Iterable

MAGIC = b"MORPH2\0\0"


def _uvarint(n: int) -> bytes:
    if n < 0:
        raise ValueError("varints are unsigned")
    out = bytearray()
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _read_uvarint(buf: memoryview, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        if pos >= len(buf) or shift > 63:
            raise ValueError("invalid or truncated varint")
        b = buf[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        if not b & 0x80:
            return value, pos
        shift += 7


def _encode_sparse(indices: list[int]) -> bytes:
    out = bytearray()
    prev = -1
    for idx in indices:
        out += _uvarint(idx - prev - 1)
        prev = idx
    return bytes(out)


def _decode_sparse(data: bytes, count: int, size: int) -> list[int]:
    view = memoryview(data)
    pos = 0
    prev = -1
    result = []
    for _ in range(count):
        delta, pos = _read_uvarint(view, pos)
        prev += delta + 1
        if prev >= size:
            raise ValueError("sparse index outside matrix")
        result.append(prev)
    if pos != len(view):
        raise ValueError("trailing sparse payload")
    return result


def _encode_runs(mask: list[bool], rows: int, cols: int) -> bytes:
    out = bytearray()
    for r in range(rows):
        row = mask[r * cols:(r + 1) * cols]
        runs = []
        i = 0
        while i < cols:
            if not row[i]:
                i += 1
                continue
            start = i
            while i < cols and row[i]:
                i += 1
            runs.append((start, i - start))
        out += _uvarint(len(runs))
        prev_end = 0
        for start, length in runs:
            out += _uvarint(start - prev_end)
            out += _uvarint(length)
            prev_end = start + length
    return bytes(out)


def _decode_runs(data: bytes, rows: int, cols: int) -> list[int]:
    view = memoryview(data)
    pos = 0
    indices = []
    for r in range(rows):
        n, pos = _read_uvarint(view, pos)
        prev_end = 0
        for _ in range(n):
            gap, pos = _read_uvarint(view, pos)
            length, pos = _read_uvarint(view, pos)
            start = prev_end + gap
            end = start + length
            if length == 0 or end > cols:
                raise ValueError("invalid row run")
            indices.extend(r * cols + c for c in range(start, end))
            prev_end = end
    if pos != len(view):
        raise ValueError("trailing run payload")
    return indices


def _encode_bitmap(mask: list[bool]) -> bytes:
    out = bytearray((len(mask) + 7) // 8)
    for i, bit in enumerate(mask):
        if bit:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def _decode_bitmap(data: bytes, size: int) -> list[int]:
    if len(data) != (size + 7) // 8:
        raise ValueError("bitmap length mismatch")
    if size & 7 and data[-1] >> (size & 7):
        raise ValueError("nonzero bitmap padding")
    return [i for i in range(size) if data[i >> 3] & (1 << (i & 7))]


def encode_mask(mask: list[bool], rows: int, cols: int) -> dict:
    if len(mask) != rows * cols:
        raise ValueError("mask shape mismatch")
    count = sum(mask)
    if count == 0:
        return {"kind": "zero", "count": 0, "data": ""}
    if count == len(mask):
        return {"kind": "one", "count": count, "data": ""}
    candidates = [
        ("sparse", _encode_sparse([i for i, x in enumerate(mask) if x])),
        ("runs", _encode_runs(mask, rows, cols)),
        ("bitmap", _encode_bitmap(mask)),
    ]
    kind, payload = min(candidates, key=lambda item: len(item[1]))
    return {"kind": kind, "count": count, "data": payload.hex()}


def decode_mask(record: dict, rows: int, cols: int) -> list[int]:
    size = rows * cols
    kind, count = record["kind"], int(record["count"])
    data = bytes.fromhex(record["data"])
    if not 0 <= count <= size:
        raise ValueError("invalid membership count")
    if kind == "zero":
        if count != 0 or data:
            raise ValueError("invalid zero mask")
        return []
    if kind == "one":
        if count != size or data:
            raise ValueError("invalid one mask")
        return list(range(size))
    if kind == "sparse":
        indices = _decode_sparse(data, count, size)
    elif kind == "runs":
        indices = _decode_runs(data, rows, cols)
    elif kind == "bitmap":
        indices = _decode_bitmap(data, size)
    else:
        raise ValueError(f"unknown mask kind: {kind}")
    if len(indices) != count or len(set(indices)) != count:
        raise ValueError("membership count or uniqueness mismatch")
    return indices


def pack_codes(codes: bytes) -> bytes:
    """Pack two 4-bit codes per byte; even position occupies low nibble."""
    out = bytearray((len(codes) + 1) // 2)
    for i, value in enumerate(codes):
        if value > 15:
            raise ValueError("code outside 4-bit range")
        out[i >> 1] |= value << (4 if i & 1 else 0)
    return bytes(out)


def unpack_codes(data: bytes, count: int) -> bytes:
    if len(data) != (count + 1) // 2:
        raise ValueError("packed code length mismatch")
    out = bytearray(count)
    for i in range(count):
        out[i] = (data[i >> 1] >> (4 if i & 1 else 0)) & 15
    if count & 1 and data[-1] & 0xF0:
        raise ValueError("nonzero packed-code padding")
    return bytes(out)


def encode_expert(codes: bytes, rows: int, cols: int, scales: bytes = b"") -> dict:
    if len(codes) != rows * cols or any(v > 15 for v in codes):
        raise ValueError("codes must contain one 4-bit value per matrix position")
    classes = []
    for value in range(16):
        mask = [x == value for x in codes]
        classes.append(encode_mask(mask, rows, cols))
    return {
        "shape": [rows, cols],
        "classes": classes,
        "scales": scales.hex(),
        "code_count": len(codes),
    }


def decode_expert(record: dict) -> tuple[bytes, bytes]:
    rows, cols = map(int, record["shape"])
    size = rows * cols
    classes = record["classes"]
    if len(classes) != 16:
        raise ValueError("exactly 16 class masks are required")
    output = bytearray(size)
    seen = bytearray(size)
    for value, mask_record in enumerate(classes):
        indices = decode_mask(mask_record, rows, cols)
        for idx in indices:
            if seen[idx]:
                raise ValueError("overlapping class memberships")
            seen[idx] = 1
            output[idx] = value
    if not all(seen):
        raise ValueError("class masks do not cover every matrix position")
    return bytes(output), bytes.fromhex(record["scales"])


def encode_bundle(experts: dict[str, dict]) -> bytes:
    """Serialize expert records with exact shared-record deduplication."""
    records = {}
    refs = {}
    for name, record in experts.items():
        key = json.dumps(record, sort_keys=True, separators=(",", ":"))
        if key not in records:
            records[key] = len(records)
        refs[name] = records[key]
    unique = [None] * len(records)
    for key, idx in records.items():
        unique[idx] = json.loads(key)
    body = json.dumps({"records": unique, "experts": refs},
                      sort_keys=True, separators=(",", ":")).encode()
    return MAGIC + struct.pack("<Q", len(body)) + body


def decode_bundle(blob: bytes) -> dict[str, tuple[bytes, bytes]]:
    if len(blob) < 16 or blob[:8] != MAGIC:
        raise ValueError("invalid MORPH bundle header")
    size = struct.unpack("<Q", blob[8:16])[0]
    if size != len(blob) - 16:
        raise ValueError("bundle payload length mismatch")
    payload = json.loads(blob[16:])
    records = payload["records"]
    result = {}
    for name, idx in payload["experts"].items():
        if not 0 <= idx < len(records):
            raise ValueError("invalid expert record reference")
        result[name] = decode_expert(records[idx])
    return result


def baseline_size(codes: bytes, scales: bytes) -> int:
    return len(pack_codes(codes)) + len(scales)
