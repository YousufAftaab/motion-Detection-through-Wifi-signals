"""Experimental single-link CSI motion detection with hysteresis."""

from __future__ import annotations

from collections import deque
import time
from typing import Optional


class MotionDetector:
    """Classifies real-time CSI disturbance levels without fabricating human identity."""

    def __init__(self, event_maxlen: int = 50) -> None:
        self.sensitivity: float = 1.0
        self.state: str = "Sensor disconnected"
        self.intensity: Optional[float] = None
        self.events: deque[dict] = deque(maxlen=event_maxlen)

        self._above_possible_since: Optional[float] = None
        self._above_motion_since: Optional[float] = None
        self._below_exit_since: Optional[float] = None
        self._min_confirm_s: float = 0.25
        self._release_hold_s: float = 0.8

    def set_sensitivity(self, value: float) -> float:
        self.sensitivity = max(0.5, min(float(value), 2.5))
        return self.sensitivity

    def _transition(self, new_state: str, now: float, intensity: Optional[float]) -> None:
        if new_state == self.state:
            return
        self.state = new_state
        if new_state in ("Motion detected", "Calm environment", "Possible motion"):
            self.events.appendleft({
                "timestamp": round(now, 3),
                "state": new_state,
                "intensity": round(intensity, 4) if intensity is not None else None,
            })

    def update(
        self,
        *,
        serial_connected: bool,
        has_fresh_data: bool,
        calibrating: bool,
        calibrated: bool,
        rolling_std: Optional[float],
        baseline_diff: Optional[float],
        possible_thr: Optional[float],
        motion_thr: Optional[float],
        now: Optional[float] = None,
    ) -> dict:
        now = now if now is not None else time.time()

        if not serial_connected:
            self.intensity = None
            self._reset_timers()
            self._transition("Sensor disconnected", now, None)
            return self.status(possible_thr, motion_thr)

        if not has_fresh_data or rolling_std is None:
            self.intensity = None
            self._reset_timers()
            self._transition("Waiting for data", now, None)
            return self.status(possible_thr, motion_thr)

        # Blend short-window subcarrier fluctuation with optional baseline deviation.
        score = rolling_std if baseline_diff is None else (0.75 * rolling_std + 0.25 * baseline_diff)
        self.intensity = round(score, 4)

        if calibrating:
            self._reset_timers()
            self._transition("Calibrating", now, score)
            return self.status(possible_thr, motion_thr)

        if not calibrated or possible_thr is None or motion_thr is None:
            self._reset_timers()
            self._transition("Uncertain detection", now, score)
            return self.status(possible_thr, motion_thr)

        eff_possible, eff_motion, eff_exit = self.effective_thresholds(possible_thr, motion_thr)

        if score >= eff_motion:
            self._below_exit_since = None
            if self._above_motion_since is None:
                self._above_motion_since = now
            if now - self._above_motion_since >= self._min_confirm_s:
                self._transition("Motion detected", now, score)
            elif self.state != "Motion detected":
                self._transition("Possible motion", now, score)
        elif score >= eff_possible:
            self._below_exit_since = None
            self._above_motion_since = None
            if self._above_possible_since is None:
                self._above_possible_since = now
            if self.state != "Motion detected" and (now - self._above_possible_since >= 0.15):
                self._transition("Possible motion", now, score)
        else:
            self._above_possible_since = None
            self._above_motion_since = None
            if score <= eff_exit:
                if self._below_exit_since is None:
                    self._below_exit_since = now
                if self.state != "Calm environment" and (now - self._below_exit_since >= self._release_hold_s):
                    self._transition("Calm environment", now, score)
                elif self.state not in ("Motion detected", "Possible motion"):
                    self._transition("Calm environment", now, score)

        return self.status(possible_thr, motion_thr)

    def _reset_timers(self) -> None:
        self._above_possible_since = None
        self._above_motion_since = None
        self._below_exit_since = None

    def effective_thresholds(
        self, possible_thr: Optional[float], motion_thr: Optional[float]
    ) -> tuple[Optional[float], Optional[float], Optional[float]]:
        if possible_thr is None or motion_thr is None:
            return None, None, None
        eff_possible = possible_thr / self.sensitivity
        eff_motion = motion_thr / self.sensitivity
        eff_exit = eff_possible * 0.8
        return eff_possible, eff_motion, eff_exit

    def status(self, possible_thr: Optional[float], motion_thr: Optional[float]) -> dict:
        eff_possible, eff_motion, eff_exit = self.effective_thresholds(possible_thr, motion_thr)
        return {
            "state": self.state,
            "experimental_note": "Experimental CSI disturbance indicator (not confirmed human identification; LOCATION UNKNOWN).",
            "intensity": self.intensity,
            "sensitivity": round(self.sensitivity, 2),
            "effective_possible_threshold": round(eff_possible, 5) if eff_possible is not None else None,
            "effective_motion_threshold": round(eff_motion, 5) if eff_motion is not None else None,
            "effective_exit_threshold": round(eff_exit, 5) if eff_exit is not None else None,
            "events": list(self.events),
        }
