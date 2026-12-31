"""Temporal sliding-window debouncer to suppress single-frame false positives."""
from __future__ import annotations

from collections import deque

from .types import AlarmState, DetectionBox


class TemporalDebouncer:
    """Require `min_hits` positive frames within `window_size` frames to activate alarm."""

    def __init__(
        self,
        window_size: int = 8,
        min_hits: int = 5,
        min_confidence: float = 0.35,
        cooldown_s: float = 5.0,
    ) -> None:
        if window_size < 1 or min_hits < 1 or min_hits > window_size:
            raise ValueError("Require 1 <= min_hits <= window_size")
        self.window_size = window_size
        self.min_hits = min_hits
        self.min_confidence = min_confidence
        self.cooldown_s = cooldown_s
        self._history: deque[bool] = deque(maxlen=window_size)
        self._consecutive_hits = 0
        self._last_active_ts = -1e9

    def update(self, detections: list[DetectionBox], timestamp_s: float) -> AlarmState:
        valid = [d for d in detections if d.confidence >= self.min_confidence and d.label in {"fire", "smoke"}]
        hit = len(valid) > 0
        self._history.append(hit)
        self._consecutive_hits = self._consecutive_hits + 1 if hit else 0

        hits_in_window = sum(1 for h in self._history if h)
        if hits_in_window >= self.min_hits:
            self._last_active_ts = timestamp_s
            active = True
        elif self._last_active_ts >= 0.0 and (timestamp_s - self._last_active_ts) <= self.cooldown_s:
            active = True
        else:
            active = False

        fire_count = sum(1 for d in valid if d.label == "fire")
        smoke_count = sum(1 for d in valid if d.label == "smoke")
        max_conf = max((d.confidence for d in valid), default=0.0)

        return AlarmState(
            active=active,
            fire_count=fire_count,
            smoke_count=smoke_count,
            max_confidence=round(float(max_conf), 4),
            consecutive_hits=self._consecutive_hits,
        )
