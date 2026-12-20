"""Bounded-queue asynchronous local CSI recorder with guided presets and countdown."""

from __future__ import annotations

import json
from pathlib import Path
import queue
import re
import threading
import time
from typing import Optional

from backend import config
from backend.signal_processor import CSIFrame


class CSIRecorder:
    """Writes genuine CSI frames asynchronously via a bounded queue."""

    def __init__(
        self,
        recordings_dir: Path,
        max_duration_s: float = config.DEFAULT_RECORDING_MAX_DURATION_S,
        queue_maxlen: int = config.RECORDING_QUEUE_MAXLEN,
    ) -> None:
        self.recordings_dir = recordings_dir
        self.max_duration_s = max_duration_s
        self.queue_maxlen = queue_maxlen

        self._state_lock = threading.Lock()
        self._queue: queue.Queue[Optional[dict]] = queue.Queue(maxsize=queue_maxlen)
        self._writer_stop = threading.Event()
        self._pending_summary: Optional[dict] = None
        self._writer_thread: Optional[threading.Thread] = None

        self.active = False
        self.phase: str = "idle"  # idle | countdown | recording
        self.label = ""
        self.countdown_s: float = config.DEFAULT_RECORDING_COUNTDOWN_S
        self.duration_limit_s: float = max_duration_s
        self._countdown_start_mono: Optional[float] = None
        self._record_start_mono: Optional[float] = None
        self._started_at_wall: Optional[float] = None
        self.current_file: Optional[Path] = None

        self.frame_count = 0
        self.overflow_dropped_frames = 0
        self.last_stop_reason: Optional[str] = None
        self._quality_sum = 0.0
        self._quality_count = 0
        self._subcarrier_sum = 0
        self._first_frame_mono: Optional[float] = None
        self._last_frame_mono: Optional[float] = None

        self._cached_files: list[dict] = []
        self._refresh_cache()

    def _refresh_cache(self) -> None:
        if not self.recordings_dir.exists():
            self._cached_files = []
            return
        items = []
        for path in sorted(self.recordings_dir.glob("csi_*.jsonl"), reverse=True):
            try:
                stat = path.stat()
            except OSError:
                continue
            items.append({
                "name": path.name,
                "size_bytes": stat.st_size,
                "modified_at": round(stat.st_mtime, 2),
                "active": self.active and self.current_file == path,
            })
        self._cached_files = items

    def start(
        self,
        label: str = "controlled_walking",
        countdown_s: float = config.DEFAULT_RECORDING_COUNTDOWN_S,
        duration_s: float = config.DEFAULT_RECORDING_MAX_DURATION_S,
        calibration_meta: Optional[dict] = None,
        processing_config: Optional[dict] = None,
        now_mono: Optional[float] = None,
    ) -> dict:
        if self.active:
            self.stop(reason="restarted")

        safe_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip() or "capture")[:40]
        now_mono = now_mono if now_mono is not None else time.monotonic()
        countdown_clamped = max(0.0, min(float(countdown_s), 30.0))
        duration_clamped = max(5.0, min(float(duration_s), self.max_duration_s))

        with self._state_lock:
            self.recordings_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            path = self.recordings_dir / f"csi_{stamp}_{safe_label}.jsonl"
            # Drain any leftover sentinel/items
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

            self.active = True
            self.label = safe_label
            self.countdown_s = countdown_clamped
            self.duration_limit_s = duration_clamped
            self.current_file = path
            self.frame_count = 0
            self.overflow_dropped_frames = 0
            self.last_stop_reason = None
            self._quality_sum = 0.0
            self._quality_count = 0
            self._subcarrier_sum = 0
            self._first_frame_mono = None
            self._last_frame_mono = None
            self._started_at_wall = time.time()
            self._pending_summary = None
            self._writer_stop.clear()

            if countdown_clamped > 0.0:
                self.phase = "countdown"
                self._countdown_start_mono = now_mono
                self._record_start_mono = None
            else:
                self.phase = "recording"
                self._countdown_start_mono = None
                self._record_start_mono = now_mono

            header = {
                "type": "metadata",
                "label": safe_label,
                "started_at": self._started_at_wall,
                "countdown_s": countdown_clamped,
                "duration_limit_s": duration_clamped,
                "processing_config": processing_config or {
                    "feature_version": config.FEATURE_VERSION,
                    "short_window_s": config.SHORT_WINDOW_S,
                    "medium_window_s": config.MEDIUM_WINDOW_S,
                    "long_window_s": config.LONG_WINDOW_S,
                    "min_subcarrier_validity_ratio": config.MIN_SUBCARRIER_VALIDITY_RATIO,
                },
                "calibration": calibration_meta or {},
            }
            self._writer_thread = threading.Thread(
                target=self._writer_loop,
                args=(path, header),
                name="csi-recorder-writer",
                daemon=True,
            )
            self._writer_thread.start()
            self._refresh_cache()
            return self.status(now_mono)

    def _writer_loop(self, path: Path, header: dict) -> None:
        lines_written = 0
        with path.open("w", encoding="utf-8") as fp:
            fp.write(json.dumps(header) + "\n")
            fp.flush()
            while True:
                try:
                    item = self._queue.get(timeout=0.05)
                except queue.Empty:
                    if self._writer_stop.is_set():
                        break
                    continue
                if item is None:
                    break
                fp.write(json.dumps(item) + "\n")
                lines_written += 1
                if lines_written % 50 == 0:
                    fp.flush()
            if self._pending_summary is not None:
                fp.write(json.dumps(self._pending_summary) + "\n")
            fp.flush()

    def tick(self, now_mono: Optional[float] = None) -> None:
        now_mono = now_mono if now_mono is not None else time.monotonic()
        should_stop = False
        with self._state_lock:
            if not self.active:
                return
            if self.phase == "countdown" and self._countdown_start_mono is not None:
                if now_mono - self._countdown_start_mono >= self.countdown_s:
                    self.phase = "recording"
                    self._record_start_mono = now_mono
                    self._started_at_wall = time.time()
            if self.phase == "recording" and self._record_start_mono is not None:
                if now_mono - self._record_start_mono >= self.duration_limit_s:
                    should_stop = True
        if should_stop:
            self.stop(reason="duration_limit_reached", now_mono=now_mono)

    def enqueue_frame(self, frame: CSIFrame, features: dict, motion_state: str) -> None:
        self.tick(frame.monotonic_s)
        with self._state_lock:
            if not self.active or self.phase != "recording":
                return
            if self._first_frame_mono is None:
                self._first_frame_mono = frame.monotonic_s
            self._last_frame_mono = frame.monotonic_s

            q_val = features.get("signal_quality")
            if q_val is not None:
                self._quality_sum += float(q_val)
                self._quality_count += 1
            self._subcarrier_sum += int(frame.active_subcarriers)

            record = {
                "type": "csi",
                "t": frame.timestamp_s,
                "mono_t": frame.monotonic_s,
                "seq": frame.seq_id,
                "esp_ts_us": frame.esp_timestamp_us,
                "rssi": frame.rssi,
                "noise_floor": frame.noise_floor,
                "channel": frame.channel,
                "bw": frame.bandwidth,
                "len": frame.payload_len,
                "first_word_invalid": frame.first_word_invalid,
                "active_subcarriers": frame.active_subcarriers,
                "signal_quality": round(float(q_val), 4) if q_val is not None else None,
                "mean_amp": round(float(frame.mean_amplitude), 3),
                "motion_score": features.get("motion_score"),
                "short_rolling_std": features.get("short_rolling_std"),
                "medium_rolling_std": features.get("medium_rolling_std"),
                "long_rolling_std": features.get("long_rolling_std"),
                "temporal_delta": features.get("temporal_delta"),
                "baseline_diff": features.get("baseline_diff"),
                "motion_state": motion_state,
                "amplitudes": [round(float(x), 3) for x in frame.amplitudes.tolist()],
            }
            try:
                self._queue.put_nowait(record)
                self.frame_count += 1
            except queue.Full:
                self.overflow_dropped_frames += 1

    def stop(self, reason: str = "user_stopped", now_mono: Optional[float] = None) -> dict:
        now_mono = now_mono if now_mono is not None else time.monotonic()
        writer = None
        summary = None
        with self._state_lock:
            if not self.active:
                return self.status(now_mono)
            self.active = False
            self.phase = "idle"
            self.last_stop_reason = reason

            dur = 0.0
            if self._record_start_mono is not None:
                dur = max(0.0, now_mono - self._record_start_mono)
            rate_hz = 0.0
            if self.frame_count >= 2 and self._first_frame_mono is not None and self._last_frame_mono is not None:
                span = self._last_frame_mono - self._first_frame_mono
                if span > 0.05:
                    rate_hz = (self.frame_count - 1) / span

            summary = {
                "type": "summary",
                "label": self.label,
                "stopped_at": time.time(),
                "stop_reason": reason,
                "measurement_duration_s": round(dur, 2),
                "packet_count": self.frame_count,
                "overflow_dropped_frames": self.overflow_dropped_frames,
                "measured_sampling_rate_hz": round(rate_hz, 2),
                "mean_signal_quality": round(self._quality_sum / self._quality_count, 4) if self._quality_count else None,
                "mean_active_subcarriers": round(self._subcarrier_sum / self.frame_count, 2) if self.frame_count else None,
            }
            self._pending_summary = summary
            self._writer_stop.set()
            writer = self._writer_thread
            self._writer_thread = None

        if writer is not None and writer.is_alive():
            writer.join(timeout=3.0)

        with self._state_lock:
            self._refresh_cache()
            return self.status(now_mono)

    def delete_file(self, filename: str) -> bool:
        if not re.fullmatch(r"csi_[A-Za-z0-9_.-]+\.jsonl", filename):
            return False
        target = (self.recordings_dir / filename).resolve()
        if target.parent != self.recordings_dir.resolve() or not target.exists():
            return False
        if self.active and self.current_file == target:
            self.stop(reason="deleted")
        target.unlink()
        with self._state_lock:
            self._refresh_cache()
        return True

    def status(self, now_mono: Optional[float] = None) -> dict:
        now_mono = now_mono if now_mono is not None else time.monotonic()
        elapsed = 0.0
        countdown_rem = 0.0
        if self.active:
            if self.phase == "countdown" and self._countdown_start_mono is not None:
                countdown_rem = max(0.0, self.countdown_s - max(0.0, now_mono - self._countdown_start_mono))
            elif self.phase == "recording" and self._record_start_mono is not None:
                elapsed = max(0.0, now_mono - self._record_start_mono)

        return {
            "active": self.active,
            "phase": self.phase,
            "label": self.label if self.active else "",
            "filename": self.current_file.name if (self.active and self.current_file) else None,
            "countdown_s": self.countdown_s,
            "countdown_remaining_s": round(countdown_rem, 1),
            "elapsed_s": round(elapsed, 1),
            "frame_count": self.frame_count,
            "overflow_dropped_frames": self.overflow_dropped_frames,
            "max_duration_s": self.duration_limit_s if self.active else self.max_duration_s,
            "last_stop_reason": self.last_stop_reason,
            "presets": list(config.RECORDING_PRESETS),
            "files": list(self._cached_files),
        }
