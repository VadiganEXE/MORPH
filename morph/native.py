"""Native binary format support — bit-exact payload track.

Does not replace positional tables. Stores original packed bytes so
reconstruction can be byte-for-byte identical to the source payload.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Any
import struct
import numpy as np

from .errors import UnsupportedFormatError

SUPPORTED_DTYPES = {
    "float32": {"numpy": np.float32, "itemsize": 4, "table_encoding": "decimal_finite"},
    "float16": {"numpy": np.float16, "itemsize": 2, "table_encoding": "decimal_finite"},
    "bfloat16": {"numpy": None, "itemsize": 2, "table_encoding": "decimal_finite"},
    "int8": {"numpy": np.int8, "itemsize": 1, "table_encoding": "integer"},
    "uint8": {"numpy": np.uint8, "itemsize": 1, "table_encoding": "integer"},
    "int4_packed": {"numpy": None, "itemsize": 0.5, "table_encoding": "integer_code"},
    "float8_e4m3": {"numpy": None, "itemsize": 1, "table_encoding": "unsupported"},
    "float8_e5m2": {"numpy": None, "itemsize": 1, "table_encoding": "unsupported"},
    "float4": {"numpy": None, "itemsize": 0.5, "table_encoding": "unsupported"},
    "mxfp4": {"numpy": None, "itemsize": 0.5, "table_encoding": "unsupported"},
    "nvfp4": {"numpy": None, "itemsize": 0.5, "table_encoding": "unsupported"},
}


@dataclass
class NativePayload:
    tensor_id: str
    format: str
    shape: Tuple[int, ...]
    data: bytes
    endianness: str = "little"
    layout: str = "row-major"
    strides: Optional[Tuple[int, ...]] = None
    packing: Optional[str] = None
    bit_offset: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def nbytes(self) -> int:
        return len(self.data)

    def numpy_view(self) -> np.ndarray:
        info = SUPPORTED_DTYPES.get(self.format)
        if info is None or info["numpy"] is None:
            if self.format == "bfloat16":
                arr = np.frombuffer(
                    self.data, dtype="<u2" if self.endianness == "little" else ">u2"
                )
                return arr.reshape(self.shape)
            raise UnsupportedFormatError(f"no numpy view for format {self.format!r}")
        dtype = info["numpy"]
        dt = np.dtype(dtype).newbyteorder("<" if self.endianness == "little" else ">")
        return np.frombuffer(self.data, dtype=dt).reshape(self.shape)


@dataclass
class ScaleAssociation:
    association_id: str
    source_tensor_id: str
    scale_tensor_id: str
    scale_format: str
    coordinate_domain: str = "full"
    grouping_dimensions: Tuple[int, ...] = ()
    group_shape: Optional[Tuple[int, ...]] = None
    group_stride: Optional[Tuple[int, ...]] = None
    packing_order: str = "native"
    composition_order: str = "scale_after_weight"
    zero_point_tensor_id: Optional[str] = None
    hierarchical_parent: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NativeStore:
    payloads: Dict[str, NativePayload] = field(default_factory=dict)
    scale_associations: Dict[str, ScaleAssociation] = field(default_factory=dict)

    def add_payload(self, payload: NativePayload) -> None:
        self.payloads[payload.tensor_id] = payload

    def add_association(self, assoc: ScaleAssociation) -> None:
        self.scale_associations[assoc.association_id] = assoc

    def reconstruct_bytes(self, tensor_id: str) -> bytes:
        if tensor_id not in self.payloads:
            raise KeyError(f"no native payload for {tensor_id}")
        return self.payloads[tensor_id].data

    def reconstruct_array(self, tensor_id: str) -> np.ndarray:
        return self.payloads[tensor_id].numpy_view()


def pack_numpy(tensor_id: str, array: np.ndarray, format_name: Optional[str] = None) -> NativePayload:
    if format_name is None:
        format_name = str(array.dtype)
        mapping = {"float32": "float32", "float16": "float16", "int8": "int8", "uint8": "uint8"}
        format_name = mapping.get(format_name, format_name)
    if format_name not in SUPPORTED_DTYPES:
        raise UnsupportedFormatError(f"cannot pack format {format_name!r}")
    if SUPPORTED_DTYPES[format_name]["numpy"] is None and format_name != "bfloat16":
        raise UnsupportedFormatError(f"format {format_name!r} has no pack path yet")
    arr = np.ascontiguousarray(array)
    data = arr.tobytes(order="C")
    return NativePayload(
        tensor_id=tensor_id,
        format=format_name,
        shape=tuple(arr.shape),
        data=data,
        endianness="little" if arr.dtype.byteorder in ("<", "=") else "big",
        layout="row-major",
    )


def pack_int4(tensor_id: str, values: np.ndarray, nibble_order: str = "low_first") -> NativePayload:
    flat = values.astype(np.int8).ravel()
    if flat.size % 2 != 0:
        flat = np.concatenate([flat, np.array([0], dtype=np.int8)])
    out = bytearray(flat.size // 2)
    for i in range(0, flat.size, 2):
        a = int(flat[i]) & 0x0F
        b = int(flat[i + 1]) & 0x0F
        out[i // 2] = (a | (b << 4)) if nibble_order == "low_first" else (b | (a << 4))
    return NativePayload(
        tensor_id=tensor_id,
        format="int4_packed",
        shape=tuple(values.shape),
        data=bytes(out),
        packing=f"int4_{nibble_order}",
    )


def unpack_int4(payload: NativePayload) -> np.ndarray:
    nibble_order = "high_first" if (payload.packing and "high_first" in payload.packing) else "low_first"
    out = []
    for byte in payload.data:
        if nibble_order == "low_first":
            out.extend([byte & 0x0F, (byte >> 4) & 0x0F])
        else:
            out.extend([(byte >> 4) & 0x0F, byte & 0x0F])
    arr = np.array(out, dtype=np.int8)
    n = int(np.prod(payload.shape))
    return arr[:n].reshape(payload.shape)


def fp16_specials_bytes() -> Dict[str, bytes]:
    return {
        "+0": struct.pack("<H", 0x0000),
        "-0": struct.pack("<H", 0x8000),
        "+inf": struct.pack("<H", 0x7C00),
        "-inf": struct.pack("<H", 0xFC00),
        "nan_canonical": struct.pack("<H", 0x7E00),
        "max": struct.pack("<H", 0x7BFF),
        "min_pos_normal": struct.pack("<H", 0x0400),
        "min_pos_subnormal": struct.pack("<H", 0x0001),
    }


def bf16_specials_bytes() -> Dict[str, bytes]:
    return {
        "+0": struct.pack("<H", 0x0000),
        "-0": struct.pack("<H", 0x8000),
        "+inf": struct.pack("<H", 0x7F80),
        "-inf": struct.pack("<H", 0xFF80),
        "nan_canonical": struct.pack("<H", 0x7FC0),
    }
