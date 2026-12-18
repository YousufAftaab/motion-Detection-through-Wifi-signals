"""Genuine ESP32 CSI frame parsing and NumPy signal processing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class CSIFrame:
    """Single validated CSI packet received over UART from the ESP32."""

    seq_id: int
    timestamp_s: float
    esp_timestamp_us: int
    rssi: int
    noise_floor: int
    channel: int
    bandwidth: int
    payload_len: int
    first_word_invalid: int
    amplitudes: np.ndarray        # shape (N,), float32
    active_mask: np.ndarray       # shape (N,), bool
    mean_amplitude: float
    active_subcarriers: int


def parse_csi_line(line: str, arrival_time_s: float) -> Optional[CSIFrame]:
    """Parse and validate a genuine ESP32 `CSI_DATA,...` line.

    Returns None for non-CSI log lines or malformed frames.
    Never fabricates missing fields or payloads.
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

        inner = raw_payload[2:-2].strip()
        if not inner:
            return None
        raw_vals = np.fromstring(inner, dtype=np.int16, sep=",")
    except (ValueError, IndexError):
        return None

    # Validate payload byte/sample count against ESP32 header metadata.
    if raw_vals.size < 4 or raw_vals.size % 2 != 0:
        return None
    if payload_len > 0 and raw_vals.size != payload_len:
        return None

    # Espressif CSI order per subcarrier: [imaginary, real]
    pairs = raw_vals.reshape(-1, 2).astype(np.float32)
    imag = pairs[:, 0]
    real = pairs[:, 1]
    amplitudes = np.hypot(real, imag)

    # Mask invalid first word (subcarriers 0..1) when hardware flag is set,
    # and exclude zeroed guard/DC subcarriers from active amplitude averages.
    active_mask = amplitudes > 0.5
    if first_word_invalid != 0 and active_mask.size >= 2:
        active_mask[:2] = False

    active_count = int(np.count_nonzero(active_mask))
    if active_count == 0:
        return None

    mean_amp = float(np.mean(amplitudes[active_mask]))

    return CSIFrame(
        seq_id=seq_id,
        timestamp_s=arrival_time_s,
        esp_timestamp_us=esp_timestamp_us,
        rssi=rssi,
        noise_floor=noise_floor,
        channel=channel,
        bandwidth=bandwidth,
        payload_len=payload_len,
        first_word_invalid=first_word_invalid,
        amplitudes=amplitudes,
        active_mask=active_mask,
        mean_amplitude=mean_amp,
        active_subcarriers=active_count,
    )


class SignalProcessor:
    """Computes temporal CSI variance and amplitude change metrics."""

    def __init__(self, window_len: int = 32) -> None:
        self.window_len = window_len
        self._amp_window: deque[np.ndarray] = deque(maxlen=window_len)
        self._mask_window: deque[np.ndarray] = deque(maxlen=window_len)
        self._prev_vec: Optional[np.ndarray] = None
        self._expected_subcarriers: Optional[int] = None

    def reset(self) -> None:
        self._amp_window.clear()
        self._mask_window.clear()
        self._prev_vec = None
        self._expected_subcarriers = None

    def process(self, frame: CSIFrame, baseline_profile: Optional[np.ndarray] = None) -> dict:
        """Compute rolling temporal change and baseline deviation for a frame."""
        n_sub = frame.amplitudes.shape[0]
        if self._expected_subcarriers is not None and self._expected_subcarriers != n_sub:
            self.reset()
        self._expected_subcarriers = n_sub

        # Normalize each frame by its own mean amplitude to reduce AGC gain steps
        # on classic ESP32 (which lacks hardware CSI gain compensation registers).
        norm_vec = frame.amplitudes / max(frame.mean_amplitude, 1e-3)
        self._amp_window.append(norm_vec)
        self._mask_window.append(frame.active_mask)

        temporal_delta = 0.0
        if self._prev_vec is not None and self._prev_vec.shape == norm_vec.shape:
            mask = frame.active_mask
            if np.any(mask):
                temporal_delta = float(np.mean(np.abs(norm_vec[mask] - self._prev_vec[mask])))
        self._prev_vec = norm_vec

        rolling_std = 0.0
        if len(self._amp_window) >= 4:
            mat = np.stack(self._amp_window, axis=0)
            common_mask = np.all(np.stack(self._mask_window, axis=0), axis=0)
            if np.any(common_mask):
                sub_stds = np.std(mat[:, common_mask], axis=0)
                rolling_std = float(np.mean(sub_stds))

        baseline_diff = None
        if baseline_profile is not None and baseline_profile.shape == norm_vec.shape:
            mask = frame.active_mask & (baseline_profile > 0.01)
            if np.any(mask):
                baseline_diff = float(np.mean(np.abs(norm_vec[mask] - baseline_profile[mask])))

        return {
            "mean_amplitude": round(frame.mean_amplitude, 3),
            "temporal_delta": round(temporal_delta, 4),
            "rolling_std": round(rolling_std, 4),
            "baseline_diff": round(baseline_diff, 4) if baseline_diff is not None else None,
            "norm_vec": norm_vec,
        }
