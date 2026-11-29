"""Sliding-window hysteresis alert tracker for video/camera stream debouncing."""
from __future__ import annotations

from collections import deque


class TemporalAlertTracker:
    """Smooth per-frame detections into a stable alert state using sliding-window hysteresis."""

    def __init__(
        self,
        window_size: int = 8,
        trigger_ratio: float = 0.5,
        release_ratio: float = 0.25,
        min_hits: int = 3,
    ) -> None:
        if window_size < 1:
            raise ValueError(f'window_size must be >= 1, got {window_size}')
        if not 0.0 < release_ratio <= trigger_ratio <= 1.0:
            raise ValueError('Must satisfy 0 < release_ratio <= trigger_ratio <= 1')
        if min_hits < 1 or min_hits > window_size:
            raise ValueError(f'min_hits must be in [1, {window_size}], got {min_hits}')
        self.window_size = int(window_size)
        self.trigger_ratio = float(trigger_ratio)
        self.release_ratio = float(release_ratio)
        self.min_hits = int(min_hits)
        self._window: deque[str | None] = deque(maxlen=self.window_size)
        self._active = False

    def reset(self) -> None:
        """Clear accumulated window history and reset active alert state."""
        self._window.clear()
        self._active = False

    def update(self, detections: list[dict]) -> dict:
        """Push one frame's detections and return the debounced alert status."""
        if any(d.get('class_name') == 'calling' for d in detections):
            frame_label: str | None = 'calling'
        elif detections:
            frame_label = 'texting'
        else:
            frame_label = None

        self._window.append(frame_label)
        calling_hits = sum(1 for item in self._window if item == 'calling')
        texting_hits = sum(1 for item in self._window if item == 'texting')
        hit_count = calling_hits + texting_hits
        hit_ratio = hit_count / float(self.window_size)

        if not self._active:
            if hit_count >= self.min_hits and hit_ratio >= self.trigger_ratio:
                self._active = True
        elif hit_ratio < self.release_ratio:
            self._active = False

        alert_label: str | None = None
        if self._active:
            alert_label = 'calling' if (calling_hits >= texting_hits and calling_hits > 0) else 'texting'

        return {
            'active': self._active,
            'label': alert_label,
            'frame_label': frame_label,
            'hit_count': hit_count,
            'window_len': len(self._window),
            'window_size': self.window_size,
            'hit_ratio': round(hit_ratio, 3),
            'calling_hits': calling_hits,
            'texting_hits': texting_hits,
        }
