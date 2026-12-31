"""Pure-Python core logic for fire & smoke detection (hardware-agnostic)."""

from .publisher import BatchPublisher, build_payload
from .smoother import TemporalDebouncer
from .types import AlarmState, DetectionBox

__all__ = [
    "AlarmState",
    "BatchPublisher",
    "DetectionBox",
    "TemporalDebouncer",
    "build_payload",
]
