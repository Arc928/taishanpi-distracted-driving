"""Sliding-window hysteresis phone tracker and multi-event time-based DMS tracker."""
from __future__ import annotations

from collections import deque
import time

import numpy as np

try:
    from face_metrics import DriverBaselineCalibrator  # standalone board bundle
except ImportError:
    from core.face_metrics import DriverBaselineCalibrator


ALERT_PRIORITY = (
    'fatigue_eyes',
    'fatigue_nod',
    'calling',
    'texting',
    'fatigue_yawn',
    'fatigue_perclos',
    'talking_passenger',
    'looking_away',
)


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


class DmsTemporalTracker:
    """Unified multi-event temporal tracker for phone + fatigue + head-turn talking/distraction."""

    def __init__(
        self,
        window_size: int = 8,
        trigger_ratio: float = 0.5,
        release_ratio: float = 0.25,
        min_hits: int = 3,
        warmup_s: float = 3.0,
        min_calib_samples: int = 12,
        ear_ratio: float = 0.70,
        ear_max_abs: float = 0.21,
        eye_close_s: float = 1.5,
        perclos_window_s: float = 30.0,
        perclos_min_valid_s: float = 8.0,
        perclos_thr: float = 0.28,
        yawn_mar_min: float = 0.38,
        yawn_mar_delta: float = 0.24,
        yawn_min_s: float = 1.2,
        yawn_single_s: float = 2.0,
        yawn_count_window_s: float = 60.0,
        yawn_count_thr: int = 2,
        yawn_cooldown_s: float = 2.5,
        yawn_latch_s: float = 4.0,
        nod_pitch_drop_deg: float = 20.0,
        nod_min_s: float = 2.0,
        yaw_turn_deg: float = 25.0,
        turn_min_s: float = 2.5,
        turn_release_s: float = 0.6,
        turn_occlusion_hold_s: float = 4.0,
        talk_mar_delta: float = 0.07,
        talk_mar_std_thr: float = 0.035,
        talk_min_toggles: int = 2,
    ) -> None:
        self.phone_tracker = TemporalAlertTracker(
            window_size=window_size,
            trigger_ratio=trigger_ratio,
            release_ratio=release_ratio,
            min_hits=min_hits,
        )
        self.calibrator = DriverBaselineCalibrator(
            warmup_s=warmup_s,
            min_samples=min_calib_samples,
        )
        self.ear_ratio = float(ear_ratio)
        self.ear_max_abs = float(ear_max_abs)
        self.eye_close_s = float(eye_close_s)
        self.perclos_window_s = float(perclos_window_s)
        self.perclos_min_valid_s = float(perclos_min_valid_s)
        self.perclos_thr = float(perclos_thr)
        self.yawn_mar_min = float(yawn_mar_min)
        self.yawn_mar_delta = float(yawn_mar_delta)
        self.yawn_min_s = float(yawn_min_s)
        self.yawn_single_s = float(yawn_single_s)
        self.yawn_count_window_s = float(yawn_count_window_s)
        self.yawn_count_thr = int(yawn_count_thr)
        self.yawn_cooldown_s = float(yawn_cooldown_s)
        self.yawn_latch_s = float(yawn_latch_s)
        self.nod_pitch_drop_deg = float(nod_pitch_drop_deg)
        self.nod_min_s = float(nod_min_s)
        self.yaw_turn_deg = float(yaw_turn_deg)
        self.turn_min_s = float(turn_min_s)
        self.turn_release_s = float(turn_release_s)
        self.turn_occlusion_hold_s = float(turn_occlusion_hold_s)
        self.talk_mar_delta = float(talk_mar_delta)
        self.talk_mar_std_thr = float(talk_mar_std_thr)
        self.talk_min_toggles = int(talk_min_toggles)
        self._reset_face_states()

    def _reset_face_states(self) -> None:
        self._last_ts: float | None = None
        self._eye_closed_s = 0.0
        self._face_lost_s = 0.0
        self._perclos_samples: deque[tuple[float, float, float]] = deque()
        self._yawn_open_s = 0.0
        self._yawn_counted_in_open = False
        self._last_yawn_ts = -1e9
        self._yawn_latch_until = -1e9
        self._yawn_events: deque[float] = deque()
        self._nod_s = 0.0
        self._turned_s = 0.0
        self._forward_s = 0.0
        self._last_yaw_delta: float | None = None
        self._distraction_active = False
        self._distraction_label: str | None = None
        self._turn_mars: deque[float] = deque(maxlen=180)
        self._turn_mouth_open: bool | None = None
        self._turn_toggles = 0

    def reset(self) -> None:
        """Reset both phone window and face temporal states (preserving calibrated baseline)."""
        self.phone_tracker.reset()
        self._reset_face_states()

    def recalibrate(self) -> None:
        """Restart per-driver baseline calibration and clear all temporal alert states."""
        self.phone_tracker.reset()
        self.calibrator.reset()
        self._reset_face_states()

    def _update_turn_mouth(self, mar: float, mar_0: float) -> tuple[bool, float]:
        self._turn_mars.append(mar)
        open_thr = mar_0 + self.talk_mar_delta
        close_thr = mar_0 + 0.5 * self.talk_mar_delta
        if self._turn_mouth_open is None:
            self._turn_mouth_open = mar >= open_thr
        elif not self._turn_mouth_open and mar >= open_thr:
            self._turn_mouth_open = True
            self._turn_toggles += 1
        elif self._turn_mouth_open and mar <= close_thr:
            self._turn_mouth_open = False
            self._turn_toggles += 1
        mar_std = float(np.std(self._turn_mars)) if len(self._turn_mars) >= 4 else 0.0
        mouth_active = (
            self._turn_toggles >= self.talk_min_toggles
            or (mar_std >= self.talk_mar_std_thr and max(self._turn_mars) >= open_thr)
        )
        return mouth_active, mar_std

    def _clear_turn(self) -> None:
        self._turned_s = 0.0
        self._forward_s = 0.0
        self._distraction_active = False
        self._distraction_label = None
        self._turn_mars.clear()
        self._turn_mouth_open = None
        self._turn_toggles = 0
        self._last_yaw_delta = None

    def update(
        self,
        phone_detections: list[dict],
        face_metrics: dict | None = None,
        person_detected: bool = False,
        now: float | None = None,
    ) -> dict:
        """Push one frame's phone detections and face metrics, returning unified DMS status."""
        ts = time.monotonic() if now is None else float(now)
        dt = 0.0 if self._last_ts is None else max(0.0, min(1.0, ts - self._last_ts))
        self._last_ts = ts

        phone_state = self.phone_tracker.update(phone_detections)
        baseline = self.calibrator.update(face_metrics, ts)
        ear_0 = float(baseline['ear_0'])
        mar_0 = float(baseline['mar_0'])
        yaw_0 = float(baseline['yaw_0'])
        pitch_0 = float(baseline['pitch_0'])
        calibrated = bool(baseline['calibrated'])

        ear_thr = min(self.ear_max_abs, self.ear_ratio * ear_0)
        yawn_thr = max(self.yawn_mar_min, mar_0 + self.yawn_mar_delta)

        is_eye_closed = False
        is_yawning = False
        eff_ear: float | None = None
        mar_val: float | None = None
        yaw_delta: float | None = None
        pitch_delta: float | None = None
        mouth_active = False
        mar_std = 0.0

        phone_present = bool(phone_state.get('active')) or bool(phone_detections)

        if face_metrics is not None:
            self._face_lost_s = 0.0
            ear_l = float(face_metrics.get('ear_left', face_metrics.get('ear', ear_0)))
            ear_r = float(face_metrics.get('ear_right', face_metrics.get('ear', ear_0)))
            ear_avg = float(face_metrics.get('ear', 0.5 * (ear_l + ear_r)))
            mar_val = float(face_metrics.get('mar', mar_0))
            yaw_deg = float(face_metrics.get('yaw_deg', yaw_0))
            pitch_deg = float(face_metrics.get('pitch_deg', pitch_0))
            pose_ok = bool(face_metrics.get('pose_ok', True))

            yaw_delta = yaw_deg - yaw_0
            pitch_delta = pitch_deg - pitch_0
            self._last_yaw_delta = yaw_delta

            if calibrated:
                # Perspective protection: during >=25 deg head turn, use the camera-facing (larger) eye
                eff_ear = max(ear_l, ear_r) if abs(yaw_delta) > 25.0 else ear_avg
                is_eye_closed = abs(yaw_delta) <= 50.0 and eff_ear < ear_thr
                if is_eye_closed:
                    self._eye_closed_s += dt
                else:
                    self._eye_closed_s = 0.0
                self._perclos_samples.append((ts, dt, dt if is_eye_closed else 0.0))

                is_yawning = mar_val >= yawn_thr
                if is_yawning:
                    self._yawn_open_s += dt
                    if (
                        self._yawn_open_s >= self.yawn_min_s
                        and not self._yawn_counted_in_open
                        and (ts - self._last_yawn_ts) >= self.yawn_cooldown_s
                    ):
                        self._yawn_counted_in_open = True
                        self._last_yawn_ts = ts
                        self._yawn_events.append(ts)
                        if len(self._yawn_events) >= self.yawn_count_thr:
                            self._yawn_latch_until = max(self._yawn_latch_until, ts + self.yawn_latch_s)
                    if self._yawn_open_s >= self.yawn_single_s:
                        self._yawn_latch_until = max(self._yawn_latch_until, ts + self.yawn_latch_s)
                else:
                    self._yawn_open_s = 0.0
                    self._yawn_counted_in_open = False

                if pose_ok and not phone_present and pitch_delta <= -self.nod_pitch_drop_deg:
                    self._nod_s += dt
                elif phone_present or pitch_delta > (-self.nod_pitch_drop_deg + 4.0):
                    self._nod_s = 0.0

                if abs(yaw_delta) >= self.yaw_turn_deg:
                    self._forward_s = 0.0
                    self._turned_s += dt
                    mouth_active, mar_std = self._update_turn_mouth(mar_val, mar_0)
                    if self._turned_s >= self.turn_min_s:
                        self._distraction_active = True
                        self._distraction_label = 'talking_passenger' if mouth_active else 'looking_away'
                else:
                    self._forward_s += dt
                    if self._turned_s > 0.0 and self._forward_s < self.turn_release_s:
                        mouth_active, mar_std = self._update_turn_mouth(mar_val, mar_0)
                    elif self._forward_s >= self.turn_release_s:
                        self._clear_turn()
        else:
            self._face_lost_s += dt
            if self._face_lost_s > 0.5:
                self._eye_closed_s = 0.0
                self._yawn_open_s = 0.0
                self._yawn_counted_in_open = False
                self._nod_s = 0.0
            if calibrated and (
                self._turned_s > 0.0
                or (self._last_yaw_delta is not None and abs(self._last_yaw_delta) >= 20.0)
            ):
                if self._face_lost_s <= self.turn_occlusion_hold_s:
                    self._turned_s += dt
                    if self._turned_s >= self.turn_min_s:
                        self._distraction_active = True
                        if self._distraction_label is None:
                            mar_std = float(np.std(self._turn_mars)) if len(self._turn_mars) >= 4 else 0.0
                            mouth_active = self._turn_toggles >= self.talk_min_toggles or (
                                mar_std >= self.talk_mar_std_thr
                                and bool(self._turn_mars)
                                and max(self._turn_mars) >= (mar_0 + self.talk_mar_delta)
                            )
                            self._distraction_label = 'talking_passenger' if mouth_active else 'looking_away'
                else:
                    self._clear_turn()
            elif not person_detected and self._face_lost_s > self.turn_occlusion_hold_s:
                self._clear_turn()

        while self._perclos_samples and self._perclos_samples[0][0] < (ts - self.perclos_window_s):
            self._perclos_samples.popleft()
        while self._yawn_events and self._yawn_events[0] < (ts - self.yawn_count_window_s):
            self._yawn_events.popleft()

        total_valid_s = sum(item[1] for item in self._perclos_samples)
        total_closed_s = sum(item[2] for item in self._perclos_samples)
        perclos = (total_closed_s / total_valid_s) if total_valid_s > 1e-6 else 0.0

        fatigue_reasons: list[str] = []
        if calibrated:
            if self._eye_closed_s >= self.eye_close_s:
                fatigue_reasons.append('fatigue_eyes')
            if total_valid_s >= self.perclos_min_valid_s and perclos >= self.perclos_thr:
                fatigue_reasons.append('fatigue_perclos')
            if (
                len(self._yawn_events) >= self.yawn_count_thr
                or self._yawn_open_s >= self.yawn_single_s
                or ts <= self._yawn_latch_until
            ):
                fatigue_reasons.append('fatigue_yawn')
            if self._nod_s >= self.nod_min_s and not phone_present:
                fatigue_reasons.append('fatigue_nod')

        active_set: set[str] = set(fatigue_reasons)
        if phone_state.get('active') and phone_state.get('label'):
            active_set.add(str(phone_state['label']))
        if calibrated and self._distraction_active and self._distraction_label:
            active_set.add(self._distraction_label)

        active_alerts = [name for name in ALERT_PRIORITY if name in active_set]
        top_label = active_alerts[0] if active_alerts else None

        return {
            'active': bool(active_alerts),
            'label': top_label,
            'active_alerts': active_alerts,
            'phone': phone_state,
            'frame_label': phone_state['frame_label'],
            'hit_count': phone_state['hit_count'],
            'window_len': phone_state['window_len'],
            'window_size': phone_state['window_size'],
            'hit_ratio': phone_state['hit_ratio'],
            'calling_hits': phone_state['calling_hits'],
            'texting_hits': phone_state['texting_hits'],
            'fatigue': {
                'active': bool(fatigue_reasons),
                'reasons': fatigue_reasons,
                'ear': round(eff_ear, 4) if eff_ear is not None else None,
                'mar': round(mar_val, 4) if mar_val is not None else None,
                'perclos': round(perclos, 3),
                'valid_s': round(total_valid_s, 1),
                'closed_s': round(self._eye_closed_s, 2),
                'yawn_open_s': round(self._yawn_open_s, 2),
                'yawn_count_60s': len(self._yawn_events),
                'nod_s': round(self._nod_s, 2),
                'is_eye_closed': is_eye_closed,
                'is_yawning': is_yawning,
            },
            'distraction': {
                'active': bool(calibrated and self._distraction_active),
                'label': self._distraction_label if (calibrated and self._distraction_active) else None,
                'yaw_delta': round(yaw_delta, 1) if yaw_delta is not None else None,
                'pitch_delta': round(pitch_delta, 1) if pitch_delta is not None else None,
                'turned_s': round(self._turned_s, 2),
                'mouth_active': bool(mouth_active),
                'mar_std': round(mar_std, 4),
            },
            'baseline': baseline,
        }
