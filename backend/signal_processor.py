"""GhostRadar V2 CSI frame validation, multi-window processing, and shared scorer."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional

import numpy as np

from backend import config


@dataclass
class CSIFrame:
    """Single strictly validated CSI packet received over UART from the ESP32."""

    seq_id: int
    timestamp_s: float
    monotonic_s: float
    esp_timestamp_us: int
    rssi: int
    noise_floor: int
    channel: int
    bandwidth: int
    payload_len: int
    first_word_invalid: int
    iq: np.ndarray                # shape (N, 2), float32: columns [imag, real]
    amplitudes: np.ndarray        # shape (N,), float32
    phases: np.ndarray            # shape (N,), float32 (experimental)
    active_mask: np.ndarray       # shape (N,), bool
    mean_amplitude: float
    active_subcarriers: int
    valid_subcarrier_ratio: float


def parse_csi_line(
    line: str,
    arrival_time_s: float,
    monotonic_time_s: Optional[float] = None,
) -> Optional[CSIFrame]:
    """Parse and strictly validate a genuine ESP32 `CSI_DATA,...` line.

    Rejects:
    - Non-CSI log lines or wrong column counts
    - Non-positive, odd, or mismatched payload lengths
    - Incomplete or partially parsed integer payloads
    - Any CSI byte value outside the signed 8-bit range [-128, 127]
    - Frames where all subcarriers are invalid/masked
    """
    if not line.startswith("CSI_DATA,"):
        return None

    parts = line.split(",", 24)
    if len(parts) != 25:
        return None

    raw_payload = parts[24].strip()
    if not (raw_payload.startswith('"[') and raw_payload.endswith(']"')):
        return None

    try:
        seq_id = int(parts[1])
        rssi = int(parts[3])
        bandwidth = int(parts[7])
        noise_floor = int(parts[14])
        channel = int(parts[16])
        esp_timestamp_us = int(parts[18])
        payload_len = int(parts[22])
        first_word_invalid = int(parts[23])
    except (ValueError, IndexError):
        return None

    if payload_len < 4 or payload_len % 2 != 0:
        return None

    inner = raw_payload[2:-2].strip()
    if not inner:
        return None

    tokens = inner.split(",")
    if len(tokens) != payload_len:
        return None

    try:
        parsed_ints = [int(tok) for tok in tokens]
    except ValueError:
        return None

    # Validate signed 8-bit ESP32 CSI integer range [-128, 127].
    if min(parsed_ints) < -128 or max(parsed_ints) > 127:
        return None

    iq = np.array(parsed_ints, dtype=np.float32).reshape(-1, 2)
    imag = iq[:, 0]
    real = iq[:, 1]
    amplitudes = np.hypot(real, imag)
    phases = np.arctan2(imag, real)

    active_mask = amplitudes > 0.5
    if first_word_invalid != 0 and active_mask.size >= 2:
        active_mask[:2] = False

    active_count = int(np.count_nonzero(active_mask))
    if active_count == 0:
        return None

    total_subcarriers = int(amplitudes.shape[0])
    mean_amp = float(np.mean(amplitudes[active_mask]))
    mono_t = monotonic_time_s if monotonic_time_s is not None else time.monotonic()

    return CSIFrame(
        seq_id=seq_id,
        timestamp_s=arrival_time_s,
        monotonic_s=mono_t,
        esp_timestamp_us=esp_timestamp_us,
        rssi=rssi,
        noise_floor=noise_floor,
        channel=channel,
        bandwidth=bandwidth,
        payload_len=payload_len,
        first_word_invalid=first_word_invalid,
        iq=iq,
        amplitudes=amplitudes,
        phases=phases,
        active_mask=active_mask,
        mean_amplitude=mean_amp,
        active_subcarriers=active_count,
        valid_subcarrier_ratio=active_count / max(total_subcarriers, 1),
    )


def compute_motion_score(
    features: dict,
    mode: str = config.DEFAULT_SCORING_MODE,
) -> Optional[float]:
    """Shared scoring function used identically by calibration and live detection.

    Reference detector (`reference_std`) uses `short_rolling_std` (250 ms window)
    as a consistent, scientifically transparent baseline without arbitrary weights.
    """
    if not features.get("warmed_up", False):
        return None
    if mode == "reference_std":
        val = features.get("short_rolling_std")
        return float(val) if val is not None else None
    val = features.get("short_rolling_std")
    return float(val) if val is not None else None


class SignalProcessor:
    """Pre-allocated circular buffer multi-window ESP32 CSI feature extractor."""

    def __init__(
        self,
        capacity: int = config.ROLLING_BUFFER_CAPACITY,
        short_window_s: float = config.SHORT_WINDOW_S,
        medium_window_s: float = config.MEDIUM_WINDOW_S,
        long_window_s: float = config.LONG_WINDOW_S,
        min_validity_ratio: float = config.MIN_SUBCARRIER_VALIDITY_RATIO,
        warmup_min_frames: int = config.WARMUP_MIN_FRAMES,
        gap_reset_threshold: int = config.PACKET_GAP_RESET_THRESHOLD,
        time_gap_reset_s: float = config.TIME_GAP_RESET_S,
    ) -> None:
        self.capacity = capacity
        self.short_window_s = short_window_s
        self.medium_window_s = medium_window_s
        self.long_window_s = long_window_s
        self.min_validity_ratio = min_validity_ratio
        self.warmup_min_frames = warmup_min_frames
        self.gap_reset_threshold = gap_reset_threshold
        self.time_gap_reset_s = time_gap_reset_s

        self._n_sub: Optional[int] = None
        self._norm_buf: Optional[np.ndarray] = None
        self._mask_buf: Optional[np.ndarray] = None
        self._ts_buf: Optional[np.ndarray] = None
        self._arange = np.arange(self.capacity)

        self._head = 0
        self._count = 0
        self._prev_norm: Optional[np.ndarray] = None
        self._prev_mask: Optional[np.ndarray] = None
        self._prev_seq_id: Optional[int] = None
        self._prev_mono_s: Optional[float] = None
        self.window_resets = 0
        self.last_reset_reason: Optional[str] = None

    def _allocate(self, n_sub: int) -> None:
        self._n_sub = n_sub
        self._norm_buf = np.zeros((self.capacity, n_sub), dtype=np.float32)
        self._mask_buf = np.zeros((self.capacity, n_sub), dtype=bool)
        self._ts_buf = np.zeros(self.capacity, dtype=np.float64)
        self._head = 0
        self._count = 0

    def reset(self, reason: Optional[str] = None) -> None:
        self._head = 0
        self._count = 0
        self._prev_norm = None
        self._prev_mask = None
        self._prev_seq_id = None
        self._prev_mono_s = None
        if reason is not None:
            self.window_resets += 1
            self.last_reset_reason = reason

    def _window_slices(self, now_mono: float, window_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Extract chronological normalized values and masks within `window_s`."""
        assert self._norm_buf is not None and self._mask_buf is not None and self._ts_buf is not None
        if self._count == 0:
            return np.empty((0, self._n_sub or 0), dtype=np.float32), np.empty((0, self._n_sub or 0), dtype=bool)

        if self._count < self.capacity:
            ts = self._ts_buf[:self._count]
            norms = self._norm_buf[:self._count]
            masks = self._mask_buf[:self._count]
        else:
            # Linearize ring buffer in chronological order without modifying internal storage
            idx = (self._arange + self._head) % self.capacity
            ts = self._ts_buf[idx]
            norms = self._norm_buf[idx]
            masks = self._mask_buf[idx]

        cutoff = now_mono - window_s
        start_idx = int(np.searchsorted(ts, cutoff, side="left"))
        return norms[start_idx:], masks[start_idx:]

    def _all_window_slices(self, now_mono: float) -> tuple[
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
    ]:
        """Extract short, medium, and long windows in one chronological pass."""
        assert self._norm_buf is not None and self._mask_buf is not None and self._ts_buf is not None
        if self._count == 0:
            empty_n = np.empty((0, self._n_sub or 0), dtype=np.float32)
            empty_m = np.empty((0, self._n_sub or 0), dtype=bool)
            return (empty_n, empty_m), (empty_n, empty_m), (empty_n, empty_m)

        if self._count < self.capacity:
            ts = self._ts_buf[:self._count]
            i_long = int(np.searchsorted(ts, now_mono - self.long_window_s, side="left"))
            i_med = int(np.searchsorted(ts, now_mono - self.medium_window_s, side="left"))
            i_short = int(np.searchsorted(ts, now_mono - self.short_window_s, side="left"))
            norms = self._norm_buf[i_long:self._count]
            masks = self._mask_buf[i_long:self._count]
        else:
            idx = (self._arange + self._head) % self.capacity
            ts = self._ts_buf[idx]
            i_long = int(np.searchsorted(ts, now_mono - self.long_window_s, side="left"))
            i_med = int(np.searchsorted(ts, now_mono - self.medium_window_s, side="left"))
            i_short = int(np.searchsorted(ts, now_mono - self.short_window_s, side="left"))
            tail_idx = idx[i_long:]
            norms = self._norm_buf[tail_idx]
            masks = self._mask_buf[tail_idx]

        off_med = max(0, i_med - i_long)
        off_short = max(0, i_short - i_long)
        return (
            (norms[off_short:], masks[off_short:]),
            (norms[off_med:], masks[off_med:]),
            (norms, masks),
        )

    def _window_dispersion(
        self,
        norms: np.ndarray,
        masks: np.ndarray,
        compute_mad: bool = False,
    ) -> tuple[Optional[float], Optional[float], int]:
        """Compute valid-only per-subcarrier std (and optional MAD) using validity ratio."""
        n_frames = norms.shape[0]
        if n_frames < 4:
            return None, None, 0

        valid_counts = np.count_nonzero(masks, axis=0)
        qualifying = (valid_counts / float(n_frames)) >= self.min_validity_ratio
        qual_count = int(np.count_nonzero(qualifying))
        if qual_count == 0:
            return None, None, 0

        sub_norms = norms[:, qualifying]
        sub_masks = masks[:, qualifying]

        # Valid-samples-only mean and std per qualifying subcarrier
        counts_f = np.sum(sub_masks, axis=0).astype(np.float32)
        sums = np.sum(np.where(sub_masks, sub_norms, 0.0), axis=0)
        means = sums / counts_f
        diffs = np.where(sub_masks, sub_norms - means, 0.0)
        variances = np.sum(diffs * diffs, axis=0) / counts_f
        stds = np.sqrt(variances)
        mean_std = float(np.mean(stds))

        mean_mad = None
        if compute_mad:
            if bool(np.all(sub_masks)):
                medians = np.median(sub_norms, axis=0)
                mads = np.median(np.abs(sub_norms - medians), axis=0) * 1.4826
            else:
                masked_vals = np.where(sub_masks, sub_norms, np.nan)
                medians = np.nanmedian(masked_vals, axis=0)
                mads = np.nanmedian(np.abs(masked_vals - medians), axis=0) * 1.4826
            mean_mad = float(np.mean(mads))

        return mean_std, mean_mad, qual_count

    def process(
        self,
        frame: CSIFrame,
        baseline_profile: Optional[np.ndarray] = None,
        packet_rate_hz: Optional[float] = None,
    ) -> dict:
        """Process a genuine CSI frame and compute full-precision V2 features."""
        n_sub = int(frame.amplitudes.shape[0])
        if self._n_sub != n_sub or self._norm_buf is None:
            self._allocate(n_sub)
            self.reset()

        # Detect packet gaps or device reboots (sequence reset)
        gap_detected = False
        if self._prev_seq_id is not None:
            seq_delta = frame.seq_id - self._prev_seq_id
            dt = (frame.monotonic_s - self._prev_mono_s) if self._prev_mono_s is not None else 0.0
            if seq_delta < 0:
                self.reset(reason="sequence_reset")
                gap_detected = True
            elif seq_delta > self.gap_reset_threshold or dt > self.time_gap_reset_s:
                self.reset(reason=f"packet_gap_{seq_delta}")
                gap_detected = True

        # Normalize per-frame by valid mean amplitude to attenuate classic ESP32 AGC steps
        norm_vec = frame.amplitudes / max(frame.mean_amplitude, 1e-3)

        assert self._norm_buf is not None and self._mask_buf is not None and self._ts_buf is not None
        self._norm_buf[self._head] = norm_vec
        self._mask_buf[self._head] = frame.active_mask
        self._ts_buf[self._head] = frame.monotonic_s
        self._head = (self._head + 1) % self.capacity
        if self._count < self.capacity:
            self._count += 1

        # Temporal amplitude change & normalized subcarrier correlation on intersected valid mask
        temporal_delta = None
        subcarrier_corr = None
        if self._prev_norm is not None and self._prev_mask is not None and not gap_detected:
            inter_mask = frame.active_mask & self._prev_mask
            if np.count_nonzero(inter_mask) >= 4:
                cur_v = norm_vec[inter_mask]
                prev_v = self._prev_norm[inter_mask]
                temporal_delta = float(np.mean(np.abs(cur_v - prev_v)))
                cur_c = cur_v - np.mean(cur_v)
                prev_c = prev_v - np.mean(prev_v)
                denom = float(np.linalg.norm(cur_c) * np.linalg.norm(prev_c))
                if denom > 1e-6:
                    subcarrier_corr = float(np.clip(np.dot(cur_c, prev_c) / denom, -1.0, 1.0))

        self._prev_norm = norm_vec.copy()
        self._prev_mask = frame.active_mask.copy()
        self._prev_seq_id = frame.seq_id
        self._prev_mono_s = frame.monotonic_s

        # Multi-window dispersion metrics using actual monotonic timestamps
        (short_norms, short_masks), (med_norms, med_masks), (long_norms, long_masks) = (
            self._all_window_slices(frame.monotonic_s)
        )

        short_std, short_mad, short_qual = self._window_dispersion(short_norms, short_masks, compute_mad=True)
        med_std, _, _ = self._window_dispersion(med_norms, med_masks, compute_mad=False)
        long_std, _, _ = self._window_dispersion(long_norms, long_masks, compute_mad=False)

        baseline_diff = None
        baseline_corr = None
        if baseline_profile is not None and baseline_profile.shape == norm_vec.shape:
            b_mask = frame.active_mask & (baseline_profile > 0.01)
            if np.count_nonzero(b_mask) >= 4:
                cur_b = norm_vec[b_mask]
                ref_b = baseline_profile[b_mask]
                baseline_diff = float(np.mean(np.abs(cur_b - ref_b)))
                cur_bc = cur_b - np.mean(cur_b)
                ref_bc = ref_b - np.mean(ref_b)
                denom = float(np.linalg.norm(cur_bc) * np.linalg.norm(ref_bc))
                if denom > 1e-6:
                    baseline_corr = float(np.clip(np.dot(cur_bc, ref_bc) / denom, -1.0, 1.0))

        warmed_up = (self._count >= self.warmup_min_frames) and (short_std is not None)

        # Signal stability & composite signal quality indicator [0.0 .. 1.0]
        signal_stability = (1.0 / (1.0 + med_std * 10.0)) if med_std is not None else None
        snr_db = float(frame.rssi - frame.noise_floor)
        snr_score = float(np.clip((snr_db - 5.0) / 35.0, 0.0, 1.0))
        subcarrier_score = float(np.clip(frame.valid_subcarrier_ratio / 0.85, 0.0, 1.0))
        if packet_rate_hz is None:
            rate_score = 1.0 if not gap_detected else 0.5
        else:
            rate_score = float(np.clip(packet_rate_hz / 60.0, 0.0, 1.0))
        signal_quality = float(0.4 * subcarrier_score + 0.35 * snr_score + 0.25 * rate_score)

        features = {
            "feature_version": config.FEATURE_VERSION,
            "warmed_up": warmed_up,
            "gap_reset": gap_detected,
            "window_resets": self.window_resets,
            "mean_amplitude": frame.mean_amplitude,
            "active_subcarriers": frame.active_subcarriers,
            "valid_subcarrier_ratio": frame.valid_subcarrier_ratio,
            "qualifying_subcarriers": short_qual,
            "temporal_delta": temporal_delta,
            "short_rolling_std": short_std,
            "medium_rolling_std": med_std,
            "long_rolling_std": long_std,
            "rolling_std": short_std,  # alias for compatibility
            "short_mad": short_mad,
            "baseline_diff": baseline_diff,
            "subcarrier_corr": subcarrier_corr,
            "baseline_corr": baseline_corr,
            "signal_stability": signal_stability,
            "signal_quality": signal_quality,
            "norm_vec": norm_vec,
        }
        features["motion_score"] = compute_motion_score(features)
        return features
