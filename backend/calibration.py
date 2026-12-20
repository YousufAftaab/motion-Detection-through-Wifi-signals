"""GhostRadar V2 baseline calibration engine with train/validation split and atomic persistence."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Optional

import numpy as np

from backend import config
from backend.signal_processor import CSIFrame, compute_motion_score


class CalibrationManager:
    """Collects genuine still-room CSI frames, validates stability, and persists metadata."""

    def __init__(
        self,
        storage_path: Path,
        min_coverage_ratio: float = config.MIN_CALIBRATION_COVERAGE_RATIO,
        min_packet_rate_hz: float = config.MIN_CALIBRATION_PACKET_RATE_HZ,
        max_gap_ratio: float = config.MAX_CALIBRATION_GAP_RATIO,
        min_active_subcarriers: int = config.MIN_ACTIVE_SUBCARRIERS,
        min_active_ratio: float = config.MIN_ACTIVE_SUBCARRIER_RATIO,
        min_validity_ratio: float = config.MIN_SUBCARRIER_VALIDITY_RATIO,
    ) -> None:
        self.storage_path = storage_path
        self.min_coverage_ratio = min_coverage_ratio
        self.min_packet_rate_hz = min_packet_rate_hz
        self.max_gap_ratio = max_gap_ratio
        self.min_active_subcarriers = min_active_subcarriers
        self.min_active_ratio = min_active_ratio
        self.min_validity_ratio = min_validity_ratio

        self.active = False
        self.phase: str = "idle"  # idle | countdown | collecting
        self.countdown_s: float = config.DEFAULT_CALIBRATION_COUNTDOWN_S
        self.duration_s: float = config.DEFAULT_CALIBRATION_DURATION_S
        self._countdown_start_mono: Optional[float] = None
        self._collect_start_mono: Optional[float] = None
        self._expected_rate_hz: float = 100.0

        # Temporary collection buffers (released immediately on finalize/reset)
        self._norm_vectors: list[np.ndarray] = []
        self._active_masks: list[np.ndarray] = []
        self._features_list: list[dict] = []
        self._active_sub_counts: list[int] = []
        self._valid_ratios: list[float] = []
        self._gap_events: int = 0
        self._dropped_packets: int = 0
        self._last_seq_id: Optional[int] = None
        self._collect_channel: Optional[int] = None
        self._collect_bw_mhz: Optional[int] = None
        self._collect_payload_len: Optional[int] = None

        # Active validated calibration state
        self.calibrated = False
        self.calibrated_at: Optional[float] = None
        self.feature_version: Optional[str] = None
        self.channel: Optional[int] = None
        self.bandwidth_mhz: Optional[int] = None
        self.payload_len: Optional[int] = None
        self.baseline_profile: Optional[np.ndarray] = None
        self.noise_floor_std: Optional[float] = None
        self.noise_floor_mad: Optional[float] = None
        self.possible_threshold: Optional[float] = None
        self.motion_threshold: Optional[float] = None
        self.drift_threshold: Optional[float] = None
        self.sample_count: int = 0

        # Diagnostics / compatibility
        self.compatible: bool = True
        self.incompatible_reason: Optional[str] = None
        self.last_attempt_status: str = "none"  # none | succeeded | failed
        self.last_error: Optional[str] = None
        self.unstable_warning: Optional[str] = None

        self._load()

    def _clear_temp_buffers(self) -> None:
        self._norm_vectors.clear()
        self._active_masks.clear()
        self._features_list.clear()
        self._active_sub_counts.clear()
        self._valid_ratios.clear()
        self._gap_events = 0
        self._dropped_packets = 0
        self._last_seq_id = None
        self._collect_channel = None
        self._collect_bw_mhz = None
        self._collect_payload_len = None

    @staticmethod
    def _is_valid_finite(val: object, positive: bool = False) -> bool:
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            return False
        if not math.isfinite(float(val)):
            return False
        return float(val) > 0.0 if positive else float(val) >= 0.0

    def _load(self) -> None:
        if not self.storage_path.exists():
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            if data.get("feature_version") != config.FEATURE_VERSION:
                self.last_attempt_status = "failed"
                self.last_error = f"Ignored incompatible saved calibration (version {data.get('feature_version')})."
                self.unstable_warning = self.last_error
                return

            raw_prof = data.get("baseline_profile")
            if not isinstance(raw_prof, list) or len(raw_prof) < 4:
                raise ValueError("Invalid baseline_profile")
            profile = np.array(raw_prof, dtype=np.float32)
            if not np.all(np.isfinite(profile)) or np.any(profile < 0.0):
                raise ValueError("Non-finite baseline_profile")

            payload_len = data.get("payload_len")
            channel = data.get("channel")
            bw_mhz = data.get("bandwidth_mhz")
            pos_thr = data.get("possible_threshold")
            mot_thr = data.get("motion_threshold")
            drift_thr = data.get("drift_threshold")
            nf_std = data.get("noise_floor_std")
            nf_mad = data.get("noise_floor_mad")
            cal_at = data.get("calibrated_at")
            sample_cnt = data.get("sample_count")

            if not (
                isinstance(payload_len, int)
                and payload_len == profile.size * 2
                and isinstance(channel, int)
                and channel > 0
                and isinstance(bw_mhz, int)
                and bw_mhz in (20, 40)
                and isinstance(sample_cnt, int)
                and sample_cnt >= 30
                and self._is_valid_finite(pos_thr, positive=True)
                and self._is_valid_finite(mot_thr, positive=True)
                and float(mot_thr) > float(pos_thr)
                and self._is_valid_finite(nf_std)
                and self._is_valid_finite(nf_mad)
                and self._is_valid_finite(cal_at, positive=True)
            ):
                raise ValueError("Invalid calibration metadata")

            self.baseline_profile = profile
            self.calibrated = True
            self.feature_version = config.FEATURE_VERSION
            self.channel = channel
            self.bandwidth_mhz = bw_mhz
            self.payload_len = payload_len
            self.calibrated_at = float(cal_at)
            self.noise_floor_std = float(nf_std)
            self.noise_floor_mad = float(nf_mad)
            self.possible_threshold = float(pos_thr)
            self.motion_threshold = float(mot_thr)
            self.drift_threshold = float(drift_thr) if self._is_valid_finite(drift_thr, positive=True) else None
            self.sample_count = sample_cnt
            self.last_attempt_status = "succeeded"
            self.last_error = None
            self.unstable_warning = None
        except Exception as exc:
            self.calibrated = False
            self.baseline_profile = None
            self.last_attempt_status = "failed"
            self.last_error = f"Ignored corrupted saved calibration ({exc})."
            self.unstable_warning = self.last_error

    def _save(self) -> None:
        if not self.calibrated or self.baseline_profile is None:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_version": self.feature_version,
            "channel": self.channel,
            "bandwidth_mhz": self.bandwidth_mhz,
            "payload_len": self.payload_len,
            "calibrated_at": self.calibrated_at,
            "sample_count": self.sample_count,
            "noise_floor_std": self.noise_floor_std,
            "noise_floor_mad": self.noise_floor_mad,
            "possible_threshold": self.possible_threshold,
            "motion_threshold": self.motion_threshold,
            "drift_threshold": self.drift_threshold,
            "baseline_profile": [float(x) for x in self.baseline_profile.tolist()],
        }
        tmp_path = self.storage_path.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as fp:
            fp.write(json.dumps(payload, indent=2))
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, self.storage_path)

    def check_compatibility(self, channel: Optional[int], bandwidth_mhz: Optional[int], payload_len: Optional[int]) -> bool:
        if not self.calibrated:
            self.compatible = True
            self.incompatible_reason = None
            return True
        if channel is None or bandwidth_mhz is None or payload_len is None:
            return self.compatible

        reasons = []
        if self.channel != channel:
            reasons.append(f"channel changed ({self.channel} -> {channel})")
        if self.bandwidth_mhz != bandwidth_mhz:
            reasons.append(f"bandwidth changed ({self.bandwidth_mhz}MHz -> {bandwidth_mhz}MHz)")
        if self.payload_len != payload_len:
            reasons.append(f"payload length changed ({self.payload_len} -> {payload_len})")

        if reasons:
            self.compatible = False
            self.incompatible_reason = "Calibration incompatible: " + ", ".join(reasons)
        else:
            self.compatible = True
            self.incompatible_reason = None
        return self.compatible

    def start(
        self,
        duration_s: float = config.DEFAULT_CALIBRATION_DURATION_S,
        countdown_s: float = config.DEFAULT_CALIBRATION_COUNTDOWN_S,
        expected_rate_hz: float = 100.0,
        now_mono: Optional[float] = None,
    ) -> None:
        now_mono = now_mono if now_mono is not None else time.monotonic()
        self.duration_s = max(5.0, min(float(duration_s), 120.0))
        self.countdown_s = max(0.0, min(float(countdown_s), 30.0))
        self._expected_rate_hz = max(1.0, float(expected_rate_hz))
        self._clear_temp_buffers()
        self.active = True
        self.last_error = None
        self.unstable_warning = None

        if self.countdown_s > 0.0:
            self.phase = "countdown"
            self._countdown_start_mono = now_mono
            self._collect_start_mono = None
        else:
            self.phase = "collecting"
            self._countdown_start_mono = None
            self._collect_start_mono = now_mono

    def abort(self, reason: str = "Calibration aborted.") -> None:
        if not self.active:
            return
        self.active = False
        self.phase = "idle"
        self._countdown_start_mono = None
        self._collect_start_mono = None
        self._clear_temp_buffers()
        self.last_attempt_status = "failed"
        self.last_error = reason
        self.unstable_warning = reason

    def reset(self) -> None:
        self.active = False
        self.phase = "idle"
        self._countdown_start_mono = None
        self._collect_start_mono = None
        self._clear_temp_buffers()
        self.calibrated = False
        self.calibrated_at = None
        self.feature_version = None
        self.channel = None
        self.bandwidth_mhz = None
        self.payload_len = None
        self.baseline_profile = None
        self.noise_floor_std = None
        self.noise_floor_mad = None
        self.possible_threshold = None
        self.motion_threshold = None
        self.drift_threshold = None
        self.sample_count = 0
        self.compatible = True
        self.incompatible_reason = None
        self.last_attempt_status = "none"
        self.last_error = None
        self.unstable_warning = None
        if self.storage_path.exists():
            self.storage_path.unlink()

    def tick(self, now_mono: Optional[float] = None) -> None:
        if not self.active:
            return
        now_mono = now_mono if now_mono is not None else time.monotonic()
        if self.phase == "countdown" and self._countdown_start_mono is not None:
            if now_mono - self._countdown_start_mono >= self.countdown_s:
                self.phase = "collecting"
                self._collect_start_mono = now_mono
        if self.phase == "collecting" and self._collect_start_mono is not None:
            if now_mono - self._collect_start_mono >= self.duration_s:
                self._finalize(now_mono)

    def add_sample(self, frame: CSIFrame, features: dict, now_mono: Optional[float] = None) -> None:
        if not self.active:
            return
        now_mono = now_mono if now_mono is not None else frame.monotonic_s
        self.tick(now_mono)
        if not self.active or self.phase != "collecting":
            return

        # Exclude initial processing-window warm-up samples
        if not features.get("warmed_up", False):
            return

        norm_vec = features["norm_vec"]
        if self._norm_vectors and self._norm_vectors[0].shape != norm_vec.shape:
            self.abort("Calibration failed: CSI payload length changed mid-calibration.")
            return

        if self._last_seq_id is not None:
            delta = frame.seq_id - self._last_seq_id
            if delta < 0:
                self.abort("Calibration failed: ESP32 rebooted mid-calibration.")
                return
            if delta > 1:
                self._gap_events += 1
                self._dropped_packets += (delta - 1)
        self._last_seq_id = frame.seq_id

        self._collect_channel = frame.channel
        self._collect_bw_mhz = 40 if frame.bandwidth == 1 else 20
        self._collect_payload_len = frame.payload_len

        self._norm_vectors.append(norm_vec.copy())
        self._active_masks.append(frame.active_mask.copy())
        self._features_list.append({
            "warmed_up": features.get("warmed_up", False),
            "short_rolling_std": features.get("short_rolling_std"),
        })
        self._active_sub_counts.append(frame.active_subcarriers)
        self._valid_ratios.append(frame.valid_subcarrier_ratio)

        if self._collect_start_mono is not None and (now_mono - self._collect_start_mono >= self.duration_s):
            self._finalize(now_mono)

    def _fail_preserving_previous(self, reason: str) -> None:
        self.last_attempt_status = "failed"
        self.last_error = reason
        self.unstable_warning = reason

    def _finalize(self, now_mono: Optional[float] = None) -> None:
        try:
            self.active = False
            self.phase = "idle"
            count = len(self._norm_vectors)

            min_expected = max(30, int(self._expected_rate_hz * self.duration_s * self.min_coverage_ratio))
            observed_rate = count / max(self.duration_s, 1.0)
            if count < min_expected or observed_rate < self.min_packet_rate_hz:
                self._fail_preserving_previous(
                    f"Calibration rejected: insufficient coverage ({count} frames, {observed_rate:.1f} Hz; "
                    f"need >= {min_expected} frames and >= {self.min_packet_rate_hz:.0f} Hz)."
                )
                return

            med_active = float(np.median(self._active_sub_counts))
            med_ratio = float(np.median(self._valid_ratios))
            if med_active < self.min_active_subcarriers or med_ratio < self.min_active_ratio:
                self._fail_preserving_previous(
                    f"Calibration rejected: too few valid subcarriers (median {med_active:.0f}, ratio {med_ratio:.2f})."
                )
                return

            gap_ratio = self._gap_events / float(count)
            drop_ratio = self._dropped_packets / float(count + self._dropped_packets)
            if gap_ratio > self.max_gap_ratio or drop_ratio > self.max_gap_ratio:
                self._fail_preserving_previous(
                    f"Calibration rejected: excessive packet gaps ({self._gap_events} gaps, {self._dropped_packets} dropped)."
                )
                return

            # Split into training half (baseline profile) and validation half (threshold estimation)
            split = max(15, count // 2)
            train_mat = np.stack(self._norm_vectors[:split], axis=0)
            train_masks = np.stack(self._active_masks[:split], axis=0)
            train_valid_ratios = np.mean(train_masks, axis=0)
            qualifying = train_valid_ratios >= self.min_validity_ratio
            if int(np.count_nonzero(qualifying)) < self.min_active_subcarriers:
                self._fail_preserving_previous("Calibration rejected: insufficient consistently valid subcarriers.")
                return

            masked_train = np.where(train_masks, train_mat, np.nan)
            profile = np.zeros(train_mat.shape[1], dtype=np.float32)
            profile[qualifying] = np.nanmedian(masked_train[:, qualifying], axis=0).astype(np.float32)

            # Evaluate validation portion using the exact same shared scoring function
            val_scores_list: list[float] = []
            val_diffs_list: list[float] = []
            for vec, mask, feat in zip(
                self._norm_vectors[split:],
                self._active_masks[split:],
                self._features_list[split:],
            ):
                s = compute_motion_score(feat)
                if s is not None:
                    val_scores_list.append(s)
                b_mask = mask & (profile > 0.01)
                if np.count_nonzero(b_mask) >= 4:
                    val_diffs_list.append(float(np.mean(np.abs(vec[b_mask] - profile[b_mask]))))

            if len(val_scores_list) < 15:
                self._fail_preserving_previous("Calibration rejected: insufficient validation samples.")
                return

            val_scores = np.array(val_scores_list, dtype=np.float32)
            med = float(np.median(val_scores))
            mad = float(1.4826 * np.median(np.abs(val_scores - med)))
            p95 = float(np.percentile(val_scores, 95))
            p99 = float(np.percentile(val_scores, 99))

            # Reject unstable calibration rather than silently accepting motion/interference
            if (
                med > config.MAX_BASELINE_NOISE_STD
                or p99 > max(med * 3.5, med + 0.08)
                or mad > max(med * 1.5, 0.03)
            ):
                self._fail_preserving_previous(
                    f"Calibration rejected: unstable baseline (median={med:.4f}, MAD={mad:.4f}, p99={p99:.4f})."
                )
                return

            possible_thr = max(med + max(3.0 * mad, 0.010), p95 * 1.15)
            motion_thr = max(med + max(5.0 * mad, 0.018), p99 * 1.25)

            drift_thr = None
            if val_diffs_list:
                d_arr = np.array(val_diffs_list, dtype=np.float32)
                d_med = float(np.median(d_arr))
                d_mad = float(1.4826 * np.median(np.abs(d_arr - d_med)))
                drift_thr = max(d_med + max(5.0 * d_mad, 0.04), float(np.percentile(d_arr, 99)) * 1.3)

            self.calibrated = True
            self.calibrated_at = time.time()
            self.feature_version = config.FEATURE_VERSION
            self.channel = self._collect_channel
            self.bandwidth_mhz = self._collect_bw_mhz
            self.payload_len = self._collect_payload_len
            self.baseline_profile = profile
            self.noise_floor_std = med
            self.noise_floor_mad = mad
            self.possible_threshold = possible_thr
            self.motion_threshold = motion_thr
            self.drift_threshold = drift_thr
            self.sample_count = count
            self.compatible = True
            self.incompatible_reason = None
            self.last_attempt_status = "succeeded"
            self.last_error = None
            self.unstable_warning = None
            self._save()
        finally:
            self._countdown_start_mono = None
            self._collect_start_mono = None
            self._clear_temp_buffers()

    def status(self, now_mono: Optional[float] = None) -> dict:
        now_mono = now_mono if now_mono is not None else time.monotonic()
        progress = 0.0
        countdown_remaining = 0.0
        if self.active:
            if self.phase == "countdown" and self._countdown_start_mono is not None:
                elapsed_cd = max(0.0, now_mono - self._countdown_start_mono)
                countdown_remaining = max(0.0, self.countdown_s - elapsed_cd)
            elif self.phase == "collecting" and self._collect_start_mono is not None:
                elapsed = max(0.0, now_mono - self._collect_start_mono)
                progress = min(100.0, (elapsed / self.duration_s) * 100.0)

        return {
            "active": self.active,
            "phase": self.phase,
            "countdown_s": self.countdown_s,
            "countdown_remaining_s": round(countdown_remaining, 1),
            "progress_pct": round(progress, 1),
            "duration_s": self.duration_s,
            "calibrated": self.calibrated,
            "compatible": self.compatible,
            "incompatible_reason": self.incompatible_reason,
            "feature_version": self.feature_version,
            "channel": self.channel,
            "bandwidth_mhz": self.bandwidth_mhz,
            "payload_len": self.payload_len,
            "calibrated_at": self.calibrated_at,
            "sample_count": self.sample_count if not self.active else len(self._norm_vectors),
            "noise_floor_std": round(self.noise_floor_std, 5) if self.noise_floor_std is not None else None,
            "noise_floor_mad": round(self.noise_floor_mad, 5) if self.noise_floor_mad is not None else None,
            "possible_threshold": round(self.possible_threshold, 5) if self.possible_threshold is not None else None,
            "motion_threshold": round(self.motion_threshold, 5) if self.motion_threshold is not None else None,
            "drift_threshold": round(self.drift_threshold, 5) if self.drift_threshold is not None else None,
            "last_attempt_status": self.last_attempt_status,
            "last_error": self.last_error,
            "unstable_warning": self.unstable_warning,
        }
