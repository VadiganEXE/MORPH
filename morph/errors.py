"""MORPH explicit error types — no silent failures."""


class MorphError(Exception):
    """Base class for MORPH errors."""


class UnsupportedPrecisionError(MorphError):
    """Value cannot be represented exactly under the declared precision policy."""


class UnsupportedFormatError(MorphError):
    """Source format is not supported by any registered adapter."""


class SerializationError(MorphError):
    """Serialization or deserialization failed (corrupt, wrong version, etc.)."""


class InventoryError(MorphError):
    """Model inventory is incomplete or inconsistent."""
