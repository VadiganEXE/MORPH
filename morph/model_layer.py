"""Model Layer — inventory and format-adapter architecture."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable
import numpy as np

from .errors import UnsupportedFormatError, InventoryError


@dataclass
class TensorDescriptor:
    name: str
    shape: Tuple[int, ...]
    dtype_or_format: str
    layout: str = "row-major"
    strides: Optional[Tuple[int, ...]] = None
    packing: Optional[str] = None
    data: Optional[np.ndarray] = None
    data_ref: Optional[str] = None
    associated_scales: List[str] = field(default_factory=list)
    associated_zero_points: List[str] = field(default_factory=list)
    block_size: Optional[int] = None
    group_size: Optional[int] = None
    notes: str = ""


@dataclass
class ScaleDescriptor:
    name: str
    shape: Tuple[int, ...]
    dtype_or_format: str
    scope: str = "per_tensor"
    governs: List[str] = field(default_factory=list)
    hierarchical_parent: Optional[str] = None
    data: Optional[np.ndarray] = None
    data_ref: Optional[str] = None
    group_shape: Optional[Tuple[int, ...]] = None
    group_stride: Optional[Tuple[int, ...]] = None
    notes: str = ""


@dataclass
class ZeroPointDescriptor:
    name: str
    shape: Tuple[int, ...]
    dtype_or_format: str
    governs: List[str] = field(default_factory=list)
    data: Optional[np.ndarray] = None
    data_ref: Optional[str] = None
    notes: str = ""


@dataclass
class AuxiliaryAsset:
    name: str
    kind: str
    data_ref: Optional[str] = None
    content: Optional[Any] = None
    required_for_deployment: bool = True


@dataclass
class UnsupportedComponent:
    name: str
    reason: str
    suggested_action: str = "fail"


@dataclass
class ModelInventory:
    model_id: str
    source_format: str
    architecture: Dict[str, Any] = field(default_factory=dict)
    tensors: List[TensorDescriptor] = field(default_factory=list)
    scales: List[ScaleDescriptor] = field(default_factory=list)
    zero_points: List[ZeroPointDescriptor] = field(default_factory=list)
    auxiliary_assets: List[AuxiliaryAsset] = field(default_factory=list)
    unsupported: List[UnsupportedComponent] = field(default_factory=list)
    version: str = "inventory-1.0"

    def tensor_names(self) -> List[str]:
        return [t.name for t in self.tensors]

    def validate(self) -> None:
        names = set()
        for t in self.tensors:
            if t.name in names:
                raise InventoryError(f"duplicate tensor name: {t.name}")
            names.add(t.name)
        scale_names = {s.name for s in self.scales}
        for t in self.tensors:
            for s in t.associated_scales:
                if s not in scale_names:
                    raise InventoryError(
                        f"tensor {t.name} references unknown scale {s}"
                    )


@runtime_checkable
class FormatAdapter(Protocol):
    def identify(self, source: Any) -> str: ...
    def inventory(self, source: Any) -> ModelInventory: ...


class NumpyArrayAdapter:
    """Minimal adapter: wraps a dict[str, np.ndarray] as a model."""

    def identify(self, source: Any) -> str:
        if isinstance(source, dict) and all(
            isinstance(v, np.ndarray) for v in source.values()
        ):
            return "numpy_dict"
        raise UnsupportedFormatError("not a dict of numpy arrays")

    def inventory(self, source: Dict[str, np.ndarray]) -> ModelInventory:
        self.identify(source)
        inv = ModelInventory(model_id="numpy_model", source_format="numpy_dict")
        for name, arr in source.items():
            inv.tensors.append(
                TensorDescriptor(
                    name=name,
                    shape=tuple(arr.shape),
                    dtype_or_format=str(arr.dtype),
                    data=arr,
                )
            )
        inv.validate()
        return inv


def encode_inventory(
    collection,
    inventory: ModelInventory,
    max_frac_places: int = 12,
    verify: bool = True,
):
    """Encode every numerical tensor and scale in the inventory into the collection."""
    from .encoder import encode_tensor

    inventory.validate()

    for t in inventory.tensors:
        if t.data is None:
            raise InventoryError(f"tensor {t.name} has no payload data")
        encode_tensor(
            collection, t.name, t.data,
            max_frac_places=max_frac_places, verify=verify,
        )

    for s in inventory.scales:
        if s.data is None:
            continue
        encode_tensor(
            collection, f"scale:{s.name}", s.data,
            max_frac_places=max_frac_places, verify=verify,
        )

    for z in inventory.zero_points:
        if z.data is None:
            continue
        encode_tensor(
            collection, f"zero_point:{z.name}", z.data,
            max_frac_places=max_frac_places, verify=verify,
        )

    return collection
