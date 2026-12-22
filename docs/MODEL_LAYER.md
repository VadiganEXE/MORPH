# MORPH Model Layer — Inventory & Metadata Schema

This document defines the Model Layer (Layer A) required by the corrected Phase 1 specification.

The Model Layer is responsible for representing the complete model before any numerical encoding occurs.

---

## 1. Goals

- Capture every component of an input model.
- Identify the numerical format of every tensor.
- Record associations between values, scales, zero-points, and packing.
- Provide a stable inventory that the Numerical Representation Layer consumes.
- Make omissions explicit and reportable.

---

## 2. Core Concepts

### ModelInventory

Top-level object produced by a format adapter.

```text
ModelInventory
├── model_id                 # stable identifier for this model instance
├── source_format            # e.g. "gguf", "safetensors", "onnx", "custom"
├── architecture             # architecture / config metadata (dict or structured)
├── tensors[]                # list of TensorDescriptor
├── scales[]                 # list of ScaleDescriptor (may also appear as tensors)
├── zero_points[]            # list of ZeroPointDescriptor
├── auxiliary_assets[]       # tokenizer, vocab, special files, etc.
├── unsupported[]            # list of components that could not be represented
└── version                  # schema version of this inventory
```

### TensorDescriptor

```text
TensorDescriptor
├── name                     # original tensor name / key
├── shape                    # tuple of dimensions
├── dtype_or_format          # e.g. "fp32", "fp16", "bf16", "fp8_e4m3",
│                            #       "int8", "int4", "mxfp4", "nvfp4", ...
├── layout                   # row-major, blocked, packed, etc.
├── strides                  # if meaningful for the source format
├── packing                  # packing description (bits per element, order, padding)
├── data_ref                 # reference to the raw payload (or inline for small tensors)
├── associated_scales[]      # names / ids of ScaleDescriptors that govern this tensor
├── associated_zero_points[] # names / ids of ZeroPointDescriptors
├── block_size               # for block-scaled formats (or None)
├── group_size               # for group-scaled formats (or None)
└── notes                    # free-form provenance / adapter notes
```

### ScaleDescriptor

```text
ScaleDescriptor
├── name
├── shape
├── dtype_or_format          # scales may themselves be FP16, FP8, etc.
├── scope                    # "global" | "per_channel" | "per_group" | "per_block" | "hierarchical"
├── governs                  # list of tensor names this scale applies to
├── hierarchical_parent      # optional parent scale name for hierarchical scales
├── data_ref
└── notes
```

### ZeroPointDescriptor

```text
ZeroPointDescriptor
├── name
├── shape
├── dtype_or_format
├── governs
├── data_ref
└── notes
```

### AuxiliaryAsset

```text
AuxiliaryAsset
├── name
├── kind                     # "tokenizer", "vocab", "config", "other"
├── data_ref                 # or inline content for small text assets
└── required_for_deployment  # bool
```

### UnsupportedComponent

```text
UnsupportedComponent
├── name
├── reason                   # why it could not be represented
└── suggested_action         # "skip", "fail", "manual_review"
```

---

## 3. Format Adapter Interface

Every supported source format implements a common adapter contract.

```text
class FormatAdapter(Protocol):
    def identify(self, source) -> str:
        """Return a format identifier or raise if unrecognized."""

    def inventory(self, source) -> ModelInventory:
        """Produce a complete ModelInventory.

        Must list every tensor, scale, zero-point, and auxiliary asset.
        Unsupported components must appear in inventory.unsupported;
        they must never be silently dropped.
        """

    def load_payload(self, data_ref) -> bytes | array:
        """Return the raw numerical payload for a data_ref."""
```

Adapters are the only place that understands format-specific packing, endianness, and scale layouts. The Numerical Representation Layer never sees the original container format; it only sees the inventory and the payloads.

---

## 4. Rules

1. **Completeness** — Every component of the source model appears in the inventory (either as a supported descriptor or in `unsupported[]`).
2. **No silent conversion** — An adapter must not dequantize or cast to FP32 in order to “support” a format. If the format cannot yet be represented, list it as unsupported.
3. **Association preservation** — Scale and zero-point relationships must be recorded so the Numerical Representation Layer can keep them associated after encoding.
4. **Extensibility** — New formats are added by implementing a new adapter; the inventory schema itself should not need to change for each new format.

---

## 5. Relationship to the Numerical Representation Layer

The Model Layer produces a `ModelInventory`.

The Numerical Representation Layer consumes that inventory and:

- Encodes every numerical payload (weights, scales, zero-points) into the unified positional table collection.
- Records tensor boundaries and associations.
- Serializes the complete MORPH representation (inventory metadata + tables).

Reconstruction reverses the process: tables → numerical payloads → ModelInventory-equivalent structure → original model format (via a reverse adapter if needed).

---

## 6. Status

This document defines the schema and adapter contract. Concrete Python dataclasses and the first adapters (starting with a simple NumPy / safetensors path) will be added in subsequent commits after this design is accepted.
