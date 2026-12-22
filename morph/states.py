"""Tensor representation states for MORPH artifacts."""

from __future__ import annotations

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, Any


class TensorState(str, Enum):
    VERIFICATION = "verification"
    TABLE_NATIVE = "table_native"
    UNSUPPORTED = "unsupported"


@dataclass
class TensorStatus:
    tensor_id: str
    state: TensorState
    reason: str = ""
    has_verification_payload: bool = False
    has_table_encoding: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ArtifactState:
    statuses: Dict[str, TensorStatus] = field(default_factory=dict)

    def set(self, tensor_id: str, state: TensorState, **kwargs) -> TensorStatus:
        st = TensorStatus(tensor_id=tensor_id, state=state, **kwargs)
        self.statuses[tensor_id] = st
        return st

    def promote_to_table_native(self, tensor_id: str, reason: str = "") -> None:
        st = self.statuses.get(tensor_id)
        if st is None:
            st = TensorStatus(tensor_id=tensor_id, state=TensorState.TABLE_NATIVE)
            self.statuses[tensor_id] = st
        st.state = TensorState.TABLE_NATIVE
        st.reason = reason or "tables alone reconstruct source"
        st.has_table_encoding = True

    def drop_verification(self, tensor_id: str) -> None:
        st = self.statuses.get(tensor_id)
        if st is not None:
            st.has_verification_payload = False

    def table_native_ids(self):
        return [k for k, v in self.statuses.items() if v.state == TensorState.TABLE_NATIVE]

    def unsupported_ids(self):
        return [k for k, v in self.statuses.items() if v.state == TensorState.UNSUPPORTED]
