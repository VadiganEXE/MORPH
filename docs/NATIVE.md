# MORPH Native Binary Exactness

## Relationship to frozen positional tables

The positional table architecture (DESIGN.md) remains the canonical *numerical component* representation.

Native binary formats introduce bit patterns that decimal positional decomposition cannot always capture exactly (IEEE NaN payloads, subnormals as bit fields, packed nibble codes, etc.).

Therefore native support uses a **dual-track** integration:

1. **Native payload track (exact)**  
   Every tensor keeps its original packed bytes, dtype/format tag, endianness, layout, and strides. Reconstruction of the model payload is byte-for-byte from this track.

2. **Table track (component view)**  
   Where a value has a well-defined finite numerical interpretation, it may also be encoded into positional tables for sharing, analysis, and future direct execution. Table encoding never replaces the native payload for exact reconstruction.

If a format cannot yet be mapped into tables without loss, it is still *supported for exact reconstruction* via the native payload track, and reported as `table_encoding=unsupported` for the table track.

Silent substitution (e.g. casting everything to FP32) is forbidden.

## Supported native formats (Phase: this milestone)

| Format | Exact payload | Table encoding |
|--------|---------------|----------------|
| FP32   | yes           | decimal domain when finite |
| FP16   | yes           | finite values only; NaN/Inf payload via native |
| BF16   | yes           | same as FP16 |
| INT8   | yes           | exact (integer digits) |
| INT4 (packed) | yes    | exact integer codes |
| FP8 E4M3 / E5M2 | staged | native first |
| FP4 / MXFP4 / NVFP4 | staged | native first |

Unsupported formats must appear in `ModelInventory.unsupported` with a reason.

## ScaleAssociation (canonical)

```text
ScaleAssociation {
    association_id
    source_tensor_id
    scale_tensor_id
    scale_format
    zero_point_tensor_id? 
    coordinate_domain
    grouping_dimensions
    group_shape
    group_stride
    packing_order
    composition_order
    hierarchical_parent?
}
```

No fixed block size is assumed. Associations are explicit metadata.

## Reconstruction contract

```text
reconstruct_native(tensor_id) -> bytes, dtype, shape, layout
```

must equal the original adapter-extracted payload for every supported tensor.

Decimal `reconstruct_value` remains available for the table track and is not a substitute for native reconstruction.
