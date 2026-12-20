"""GhostRadar V2 deterministic CSI motion detector using monotonic timing."""

from __future__ import annotations

from collections import deque
import time
from typing import Optional

from backend import config
from backend.signal_processor import compute_motion_score


class MotionDetector:
    """Deterministic single-link CSI state machine with shared scoring and signal gating."""

    def __init__(
        self,
        event_maxlen: int = config.EVENT_LOG_MAXLEN,
        min_signal_quality: float = config.MIN_SIGNAL_QUALITY,
        min_possible_s: float = 0.15,
        min_confirm_s: float = 0.25,
        release_hold_s: float = 0.80,
    ) -> None:
        self.sensitivity: float = 1.0
        self.min_signal_quality = min_signal_quality
        self._min_possible_s = min_possible_s
        self._min_confirm_s = min_confirm_s
        self._release_hold_s = release_hold_s

        self.state: str = "Sensor disconnected"
        self.intensity: Optional[float] = None
        self.drift_score: Optional[float] = None
        self.drift_detected: bool = False
        self.signal_quality: Optional[float] = None
        self.uncertain_reason: Optional[str] = None
        self.events: deque[dict] = deque(maxlen=event_maxlen)

        self._above_possible_since: Optional[float] = None
        self._above_motion_since: Optional[float] = None
        self._below_exit_since: Optional[float] = None

    def set_sensitivity(self, value: float) -> float:
        self.sensitivity = max(0.5, min(float(value), 2.5))
        return self.sensitivity

    def reset_timers(self) -> None:
        self._above_possible_since = None
        self._above_motion_since = None
        self._below_exit_since = None

    def _transition(self, new_state: str, wall_now: float, intensity: Optional[float], reason: Optional[str] = None) -> None:
        if new_state == self.state:
            return
        self.state = new_state
        if new_state in ("Motion detected", "Calm environment", "Possible motion", "Uncertain detection"):
            self.events.appendleft({
                "timestamp": round(wall_now, 3),
                "state": new_state,
                "intensity": round(intensity, 4) if intensity is not None else None,
                "reason": reason,
            })

    def update(
        self,
        *,
        serial_connected: bool,
        has_fresh_data: bool,
        calibrating: bool,
        calibrated: bool,
        calibration_compatible: bool = True,
        incompatible_reason: Optional[str] = None,
        features: Optional[dict] = None,
        possible_thr: Optional[float] = None,
        motion_thr: Optional[float] = None,
        drift_thr: Optional[float] = None,
        mono_now: Optional[float] = None,
        wall_now: Optional[float] = None,
    ) -> dict:
        """Advance detector state once per genuine frame or stale-link transition."""
        mono_t = mono_now if mono_now is not None else time.monotonic()
        wall_t = wall_now if wall_now is not None else time.time()

        if not serial_connected:
            self.intensity = None
            self.drift_score = None
            self.drift_detected = False
            self.signal_quality = None
            self.uncertain_reason = None
            self.reset_timers()
            self._transition("Sensor disconnected", wall_t, None)
            return self.status(possible_thr, motion_thr)

        if not has_fresh_data or features is None:
            self.intensity = None
            self.drift_score = None
            self.drift_detected = False
            self.signal_quality = None
            self.uncertain_reason = None
            self.reset_timers()
            self._transition("Waiting for data", wall_t, None)
            return self.status(possible_thr, motion_thr)

        quality = features.get("signal_quality")
        self.signal_quality = float(quality) if quality is not None else None
        raw_score = compute_motion_score(features)
        self.intensity = raw_score

        b_diff = features.get("baseline_diff")
        self.drift_score = float(b_diff) if b_diff is not None else None
        self.drift_detected = bool(
            calibrated
            and calibration_compatible
            and drift_thr is not None
            and self.drift_score is not None
            and self.drift_score >= drift_thr
        )

        if calibrating:
            self.uncertain_reason = None
            self.reset_timers()
            self._transition("Calibrating", wall_t, raw_score)
            return self.status(possible_thr, motion_thr)

        if not features.get("warmed_up", False) or raw_score is None:
            self.uncertain_reason = "Processing window warming up"
            self.reset_timers()
            self._transition("Uncertain detection", wall_t, raw_score, self.uncertain_reason)
            return self.status(possible_thr, motion_thr)

        if self.signal_quality is not None and self.signal_quality < self.min_signal_quality:
            self.uncertain_reason = f"Low signal quality ({self.signal_quality:.2f} < {self.min_signal_quality:.2f})"
            self.reset_timers()
            self._transition("Uncertain detection", wall_t, raw_score, self.uncertain_reason)
            return self.status(possible_thr, motion_thr)

        if not calibrated or possible_thr is None or motion_thr is None:
            self.uncertain_reason = "Baseline calibration required"
            self.reset_timers()
            self._transition("Uncertain detection", wall_t, raw_score, self.uncertain_reason)
            return self.status(possible_thr, motion_thr)

        if not calibration_compatible:
            self.uncertain_reason = incompatible_reason or "Calibration incompatible with current link"
            self.reset_timers()
            self._transition("Uncertain detection", wall_t, raw_score, self.uncertain_reason)
            return self.status(possible_thr, motion_thr)

        self.uncertain_reason = None
        eff_possible, eff_motion, eff_exit = self.effective_thresholds(possible_thr, motion_thr)
        assert eff_possible is not None and eff_motion is not None and eff_exit is not None

        if raw_score >= eff_motion:
            self._below_exit_since = None
            if self._above_possible_since is None:
                self._above_possible_since = mono_t
            if self._above_motion_since is None:
                self._above_motion_since = mono_t
            if (mono_t - self._above_motion_since) >= self._min_confirm_s:
                self._transition("Motion detected", wall_t, raw_score)
            elif self.state != "Motion detected":
                self._transition("Possible motion", wall_t, raw_score)

        elif raw_score >= eff_possible:
            self._below_exit_since = None
            self._above_motion_since = None  # reset interrupted motion confirmation timer
            if self._above_possible_since is None:
                self._above_possible_since = mono_t
            if self.state != "Motion detected" and (mono_t - self._above_possible_since) >= self._min_possible_s:
                self._transition("Possible motion", wall_t, raw_score)

        else:
            # Score is below eff_possible: reset entry dwell timers
            self._above_possible_since = None
            self._above_motion_since = None

            if self.state in ("Motion detected", "Possible motion"):
                # Hysteresis band: only release to Calm after sustained time <= eff_exit
                if raw_score <= eff_exit:
                    if self._below_exit_since is None:
                        self._below_exit_since = mono_t
                    if (mono_t - self._below_exit_since) >= self._release_hold_s:
                        self._transition("Calm environment", wall_t, raw_score)
                else:
                    self._below_exit_since = None
            else:
                # From Uncertain/Calibrating/Calm, enter Calm cleanly without deadband lock
                self._below_exit_since = None
                self._transition("Calm environment", wall_t, raw_score)

        return self.status(possible_thr, motion_thr)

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
        """Pure read-only snapshot of current detector state (never mutates timers)."""
        eff_possible, eff_motion, eff_exit = self.effective_thresholds(possible_thr, motion_thr)
        return {
            "state": self.state,
            "experimental_note": "Experimental CSI disturbance indicator (not confirmed human identification; LOCATION UNKNOWN).",
            "uncertain_reason": self.uncertain_reason,
            "intensity": round(self.intensity, 4) if self.intensity is not None else None,
            "motion_score": round(self.intensity, 5) if self.intensity is not None else None,
            "drift_score": round(self.drift_score, 5) if self.drift_score is not None else None,
            "drift_detected": self.drift_detected,
            "signal_quality": round(self.signal_quality, 3) if self.signal_quality is not None else None,
            "sensitivity": round(self.sensitivity, 2),
            "effective_possible_threshold": round(eff_possible, 5) if eff_possible is not None else None,
            "effective_motion_threshold": round(eff_motion, 5) if eff_motion is not None else None,
            "effective_exit_threshold": round(eff_exit, 5) if eff_exit is not None else None,
            "events": list(self.events),
        }
