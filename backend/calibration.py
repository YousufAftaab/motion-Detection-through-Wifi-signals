"""Manual empty-room baseline calibration and local persistence."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np


class CalibrationManager:
    """Collects genuine baseline CSI frames and derives adaptive thresholds."""

    def __init__(self, storage_path: Path) -> None:
        self.storage_path = storage_path
        self.active = False
        self.started_at: Optional[float] = None
        self.duration_s: float = 12.0

        self._norm_vectors: list[np.ndarray] = []
        self._active_masks: list[np.ndarray] = []
        self._rolling_stds: list[float] = []
        self._temporal_deltas: list[float] = []

        self.calibrated = False
        self.calibrated_at: Optional[float] = None
        self.baseline_profile: Optional[np.ndarray] = None
        self.noise_floor_std: Optional[float] = None
        self.noise_floor_mad: Optional[float] = None
        self.possible_threshold: Optional[float] = None
        self.motion_threshold: Optional[float] = None
        self.unstable_warning: Optional[str] = None
        self.sample_count: int = 0

        self._load()

    def _load(self) -> None:
        if not self.storage_path.exists():
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            profile = np.array(data["baseline_profile"], dtype=np.float32)
            self.baseline_profile = profile
            self.calibrated = True
            self.calibrated_at = data.get("calibrated_at")
            self.noise_floor_std = data.get("noise_floor_std")
            self.noise_floor_mad = data.get("noise_floor_mad")
            self.possible_threshold = data.get("possible_threshold")
            self.motion_threshold = data.get("motion_threshold")
            self.unstable_warning = data.get("unstable_warning")
            self.sample_count = int(data.get("sample_count", 0))
        except Exception:
            self.calibrated = False
            self.baseline_profile = None

    def _save(self) -> None:
        if not self.calibrated or self.baseline_profile is None:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "calibrated_at": self.calibrated_at,
            "sample_count": self.sample_count,
            "noise_floor_std": self.noise_floor_std,
            "noise_floor_mad": self.noise_floor_mad,
            "possible_threshold": self.possible_threshold,
            "motion_threshold": self.motion_threshold,
            "unstable_warning": self.unstable_warning,
            "baseline_profile": [round(float(x), 5) for x in self.baseline_profile.tolist()],
        }
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def start(self, duration_s: float = 12.0) -> None:
        self.duration_s = max(5.0, min(float(duration_s), 60.0))
        self.active = True
        self.started_at = time.time()
        self._norm_vectors.clear()
        self._active_masks.clear()
        self._rolling_stds.clear()
        self._temporal_deltas.clear()
        self.unstable_warning = None

    def reset(self) -> None:
        self.active = False
        self.started_at = None
        self._norm_vectors.clear()
        self._active_masks.clear()
        self._rolling_stds.clear()
        self._temporal_deltas.clear()
        self.calibrated = False
        self.calibrated_at = None
        self.baseline_profile = None
        self.noise_floor_std = None
        self.noise_floor_mad = None
        self.possible_threshold = None
        self.motion_threshold = None
        self.unstable_warning = None
        self.sample_count = 0
        if self.storage_path.exists():
            self.storage_path.unlink()

    def add_sample(self, norm_vec: np.ndarray, active_mask: np.ndarray, rolling_std: float, temporal_delta: float) -> None:
        if not self.active or self.started_at is None:
            return
        if self._norm_vectors and self._norm_vectors[0].shape != norm_vec.shape:
            return

        self._norm_vectors.append(norm_vec.copy())
        self._active_masks.append(active_mask.copy())
        self._rolling_stds.append(rolling_std)
        self._temporal_deltas.append(temporal_delta)

        if time.time() - self.started_at >= self.duration_s:
            self._finalize()

    def check_timeout(self) -> None:
        if self.active and self.started_at is not None:
            if time.time() - self.started_at >= self.duration_s:
                self._finalize()

    def _finalize(self) -> None:
        self.active = False
        count = len(self._norm_vectors)
        if count < 30:
            self.unstable_warning = f"Calibration failed: only {count} valid frames received (need >= 30)."
            return

        mat = np.stack(self._norm_vectors, axis=0)
        common_mask = np.all(np.stack(self._active_masks, axis=0), axis=0)
        profile = np.median(mat, axis=0)
        profile[~common_mask] = 0.0

        stds = np.array(self._rolling_stds[4:] if len(self._rolling_stds) > 4 else self._rolling_stds, dtype=np.float32)
        med = float(np.median(stds))
        mad = float(1.4826 * np.median(np.abs(stds - med)))
        p95 = float(np.percentile(stds, 95))
        p99 = float(np.percentile(stds, 99))

        warning = None
        if p99 > max(med * 3.5, med + 0.08):
            warning = "Elevated variance spikes observed during calibration; recalibrate in a still room if false positives occur."

        # Adaptive thresholds grounded in observed baseline variance + safety floor
        possible_thr = max(med + max(3.0 * mad, 0.012), p95 * 1.15)
        motion_thr = max(med + max(5.0 * mad, 0.022), p99 * 1.25)

        self.calibrated = True
        self.calibrated_at = time.time()
        self.baseline_profile = profile
        self.noise_floor_std = round(med, 5)
        self.noise_floor_mad = round(mad, 5)
        self.possible_threshold = round(possible_thr, 5)
        self.motion_threshold = round(motion_thr, 5)
        self.unstable_warning = warning
        self.sample_count = count
        self._save()

    def status(self) -> dict:
        progress = 0.0
        if self.active and self.started_at is not None:
            elapsed = max(0.0, time.time() - self.started_at)
            progress = min(100.0, (elapsed / self.duration_s) * 100.0)
        return {
            "active": self.active,
            "progress_pct": round(progress, 1),
            "duration_s": self.duration_s,
            "calibrated": self.calibrated,
            "calibrated_at": self.calibrated_at,
            "sample_count": self.sample_count if not self.active else len(self._norm_vectors),
            "noise_floor_std": self.noise_floor_std,
            "noise_floor_mad": self.noise_floor_mad,
            "possible_threshold": self.possible_threshold,
            "motion_threshold": self.motion_threshold,
            "unstable_warning": self.unstable_warning,
        }
