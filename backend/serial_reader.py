"""Thread-safe serial reader for genuine ESP32 CSI_DATA streams (V2)."""

from __future__ import annotations

from collections import deque
import threading
import time
from typing import Optional

import serial

from backend import config
from backend.calibration import CalibrationManager
from backend.motion_detector import MotionDetector
from backend.recorder import CSIRecorder
from backend.signal_processor import CSIFrame, SignalProcessor, parse_csi_line


class CSISerialService:
    """Continuously reads genuine ESP32 UART packets into bounded buffers.

    `get_snapshot()` is strictly read-only and never mutates detector or file state.
    Disk writes and calibration file persistence never execute inside `self._lock`.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.port = config.SERIAL_PORT
        self.baudrate = config.SERIAL_BAUDRATE
        self.connection_status = "disconnected"
        self.last_error: Optional[str] = None
        self.connected_since_mono: Optional[float] = None
        self.session_id: int = 0

        self.processor = SignalProcessor()
        self.calibration = CalibrationManager(config.CALIBRATION_FILE)
        self.detector = MotionDetector(event_maxlen=config.EVENT_LOG_MAXLEN)
        self.recorder = CSIRecorder(config.RECORDINGS_DIR, config.DEFAULT_RECORDING_MAX_DURATION_S)

        self.valid_packets = 0
        self.malformed_lines = 0
        self.dropped_packets = 0
        self.device_reboots = 0
        self._last_seq_id: Optional[int] = None
        self._recent_mono_ts: deque[float] = deque(maxlen=400)
        self._last_packet_mono: Optional[float] = None
        self._latest_frame: Optional[CSIFrame] = None
        self._latest_features: Optional[dict] = None
        self._timeseries: deque[dict] = deque(maxlen=config.TIMESERIES_MAXLEN)
        self._last_ts_push_mono = 0.0
        self._ts_seq = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="csi-serial-reader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.recorder.stop(reason="server_shutdown")

    def _run(self) -> None:
        while not self._stop_event.is_set():
            ser = None
            try:
                with self._lock:
                    self.connection_status = "connecting"
                ser = serial.Serial(self.port, self.baudrate, timeout=config.SERIAL_TIMEOUT_S)
                ser.dtr = False
                ser.rts = False
                now_mono = time.monotonic()
                with self._lock:
                    self.connection_status = "connected"
                    self.last_error = None
                    self.connected_since_mono = now_mono
                    self.session_id += 1
                    self._last_seq_id = None
                    self._last_packet_mono = None
                    self._recent_mono_ts.clear()
                    self._timeseries.clear()
                    self._latest_frame = None
                    self._latest_features = None
                    self.processor.reset(reason="session_connected")

                while not self._stop_event.is_set():
                    raw = ser.readline()
                    if not raw:
                        self._check_idle()
                        continue
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    wall_now = time.time()
                    mono_now = time.monotonic()
                    if line.startswith("CSI_DATA,"):
                        frame = parse_csi_line(line, wall_now, monotonic_time_s=mono_now)
                        if frame is None:
                            with self._lock:
                                self.malformed_lines += 1
                            continue
                        self._handle_frame(frame, mono_now, wall_now)
            except serial.SerialException as exc:
                self._on_disconnect("disconnected", str(exc))
                time.sleep(config.RECONNECT_DELAY_S)
            except Exception as exc:
                self._on_disconnect("error", str(exc))
                time.sleep(config.RECONNECT_DELAY_S)
            finally:
                if ser is not None and ser.is_open:
                    ser.close()

    def _on_disconnect(self, status: str, err_msg: str) -> None:
        mono_now = time.monotonic()
        wall_now = time.time()
        with self._lock:
            self.connection_status = status
            self.last_error = err_msg
            self.connected_since_mono = None
            self._last_packet_mono = None
            self._last_seq_id = None
            self.processor.reset(reason="disconnected")
            if self.calibration.active:
                self.calibration.abort("Calibration aborted: serial connection lost.")
            self.detector.update(
                serial_connected=False,
                has_fresh_data=False,
                calibrating=False,
                calibrated=self.calibration.calibrated,
                calibration_compatible=self.calibration.compatible,
                incompatible_reason=self.calibration.incompatible_reason,
                features=None,
                possible_thr=self.calibration.possible_threshold,
                motion_thr=self.calibration.motion_threshold,
                drift_thr=self.calibration.drift_threshold,
                mono_now=mono_now,
                wall_now=wall_now,
            )
            rec_active = self.recorder.active
        if rec_active:
            self.recorder.stop(reason="sensor_disconnected", now_mono=mono_now)

    def _check_idle(self) -> None:
        mono_now = time.monotonic()
        wall_now = time.time()
        stop_rec = False
        with self._lock:
            self.calibration.tick(mono_now)
            has_fresh = (
                self._last_packet_mono is not None
                and (mono_now - self._last_packet_mono) <= config.STALE_DATA_TIMEOUT_S
            )
            if not has_fresh:
                if self.calibration.active and self.calibration.phase == "collecting":
                    self.calibration.abort("Calibration aborted: CSI stream became stale.")
                self.detector.update(
                    serial_connected=(self.connection_status == "connected"),
                    has_fresh_data=False,
                    calibrating=self.calibration.active,
                    calibrated=self.calibration.calibrated,
                    calibration_compatible=self.calibration.compatible,
                    incompatible_reason=self.calibration.incompatible_reason,
                    features=None,
                    possible_thr=self.calibration.possible_threshold,
                    motion_thr=self.calibration.motion_threshold,
                    drift_thr=self.calibration.drift_threshold,
                    mono_now=mono_now,
                    wall_now=wall_now,
                )
                stop_rec = self.recorder.active and self.recorder.phase == "recording"

        self.recorder.tick(mono_now)
        if stop_rec:
            self.recorder.stop(reason="stream_stale", now_mono=mono_now)

    def _compute_packet_rate(self, mono_now: float) -> float:
        cutoff = mono_now - 2.0
        while self._recent_mono_ts and self._recent_mono_ts[0] < cutoff:
            self._recent_mono_ts.popleft()
        n = len(self._recent_mono_ts)
        if n < 2:
            return 0.0
        span = self._recent_mono_ts[-1] - self._recent_mono_ts[0]
        if span <= 0.05:
            return 0.0
        return (n - 1) / span

    def _handle_frame(self, frame: CSIFrame, mono_now: float, wall_now: float) -> None:
        # Compute packet rate and NumPy features outside or with minimal lock hold
        with self._lock:
            baseline_profile = self.calibration.baseline_profile
            self._recent_mono_ts.append(mono_now)
            pkt_rate = self._compute_packet_rate(mono_now)

        # Single-writer processor belongs to serial thread, so heavy NumPy math runs lock-free
        features = self.processor.process(
            frame,
            baseline_profile=baseline_profile,
            packet_rate_hz=pkt_rate if pkt_rate > 0.0 else None,
        )

        with self._lock:
            self.valid_packets += 1
            if self._last_seq_id is not None:
                if frame.seq_id < self._last_seq_id:
                    self.device_reboots += 1
                elif frame.seq_id > self._last_seq_id + 1:
                    self.dropped_packets += frame.seq_id - self._last_seq_id - 1
            self._last_seq_id = frame.seq_id
            self._last_packet_mono = mono_now

            bw_mhz = 40 if frame.bandwidth == 1 else 20
            compatible = self.calibration.check_compatibility(frame.channel, bw_mhz, frame.payload_len)

            if self.calibration.active:
                self.calibration.add_sample(frame, features, now_mono=mono_now)

            motion = self.detector.update(
                serial_connected=True,
                has_fresh_data=True,
                calibrating=self.calibration.active,
                calibrated=self.calibration.calibrated,
                calibration_compatible=compatible,
                incompatible_reason=self.calibration.incompatible_reason,
                features=features,
                possible_thr=self.calibration.possible_threshold,
                motion_thr=self.calibration.motion_threshold,
                drift_thr=self.calibration.drift_threshold,
                mono_now=mono_now,
                wall_now=wall_now,
            )

            self._latest_frame = frame
            self._latest_features = features

            if mono_now - self._last_ts_push_mono >= (1.0 / config.WS_BROADCAST_HZ):
                self._last_ts_push_mono = mono_now
                self._ts_seq += 1
                self._timeseries.append({
                    "seq": self._ts_seq,
                    "t": round(wall_now, 2),
                    "rssi": frame.rssi,
                    "packet_rate_hz": round(pkt_rate, 1),
                    "mean_amplitude": round(float(features["mean_amplitude"]), 3),
                    "motion_intensity": motion["intensity"],
                    "drift_score": motion["drift_score"],
                })

        # Non-blocking enqueue to bounded recording queue outside self._lock
        if self.recorder.active:
            self.recorder.enqueue_frame(frame, features, motion["state"])

    # --- Thread-safe public control methods for server.py ---

    def _require_fresh_stream(self) -> float:
        mono_now = time.monotonic()
        has_fresh = (
            self.connection_status == "connected"
            and self._last_packet_mono is not None
            and (mono_now - self._last_packet_mono) <= config.STALE_DATA_TIMEOUT_S
        )
        if not has_fresh:
            raise ValueError("Cannot start without an active, fresh ESP32 CSI stream.")
        return self._compute_packet_rate(mono_now) or 100.0

    def start_calibration(self, duration_s: float, countdown_s: float) -> dict:
        with self._lock:
            pkt_rate = self._require_fresh_stream()
            self.calibration.start(
                duration_s=duration_s,
                countdown_s=countdown_s,
                expected_rate_hz=pkt_rate,
                now_mono=time.monotonic(),
            )
            return self.calibration.status()

    def reset_calibration(self) -> dict:
        with self._lock:
            self.calibration.reset()
            return self.calibration.status()

    def set_sensitivity(self, value: float) -> float:
        with self._lock:
            return self.detector.set_sensitivity(value)

    def start_recording(self, label: str, countdown_s: float, duration_s: float) -> dict:
        with self._lock:
            self._require_fresh_stream()
            cal_meta = self.calibration.status()
            proc_cfg = {
                "feature_version": config.FEATURE_VERSION,
                "short_window_s": self.processor.short_window_s,
                "medium_window_s": self.processor.medium_window_s,
                "long_window_s": self.processor.long_window_s,
                "min_validity_ratio": self.processor.min_validity_ratio,
            }
        return self.recorder.start(
            label=label,
            countdown_s=countdown_s,
            duration_s=duration_s,
            calibration_meta=cal_meta,
            processing_config=proc_cfg,
        )

    def stop_recording(self) -> dict:
        return self.recorder.stop(reason="user_stopped")

    def list_recordings(self) -> dict:
        return self.recorder.status()

    def delete_recording(self, filename: str) -> bool:
        return self.recorder.delete_file(filename)

    def get_snapshot(self, since_ts_seq: Optional[int] = None) -> dict:
        """Strictly read-only telemetry snapshot (never mutates detector or files)."""
        with self._lock:
            mono_now = time.monotonic()
            wall_now = time.time()
            has_fresh = (
                self.connection_status == "connected"
                and self._last_packet_mono is not None
                and (mono_now - self._last_packet_mono) <= config.STALE_DATA_TIMEOUT_S
            )
            pkt_rate = round(self._compute_packet_rate(mono_now), 1) if has_fresh else None
            cal_status = self.calibration.status(now_mono=mono_now)
            motion_status = self.detector.status(
                self.calibration.possible_threshold,
                self.calibration.motion_threshold,
            )

            frame = self._latest_frame if has_fresh else None
            feat = self._latest_features if has_fresh else None

            if since_ts_seq is not None:
                ts_delta = [p for p in self._timeseries if p["seq"] > since_ts_seq]
                ts_payload = {"timeseries_append": ts_delta}
            else:
                ts_payload = {"timeseries": list(self._timeseries)}

            def _r(val: Optional[float], digits: int = 4) -> Optional[float]:
                return round(float(val), digits) if val is not None else None

            return {
                "timestamp": round(wall_now, 3),
                "session_id": self.session_id,
                "ts_seq": self._ts_seq,
                "connection": {
                    "status": self.connection_status,
                    "port": self.port,
                    "baudrate": self.baudrate,
                    "has_fresh_data": has_fresh,
                    "uptime_s": round(mono_now - self.connected_since_mono, 1) if self.connected_since_mono else None,
                    "last_error": self.last_error,
                },
                "counters": {
                    "valid_packets": self.valid_packets,
                    "malformed_lines": self.malformed_lines,
                    "dropped_packets": self.dropped_packets,
                    "device_reboots": self.device_reboots,
                    "window_resets": self.processor.window_resets,
                    "packet_rate_hz": pkt_rate,
                },
                "radio": {
                    "rssi": frame.rssi if frame else None,
                    "noise_floor": frame.noise_floor if frame else None,
                    "channel": frame.channel if frame else None,
                    "bandwidth_mhz": (40 if frame.bandwidth == 1 else 20) if frame else None,
                    "payload_len": frame.payload_len if frame else None,
                    "first_word_invalid": frame.first_word_invalid if frame else None,
                    "active_subcarriers": frame.active_subcarriers if frame else None,
                    "valid_subcarrier_ratio": _r(frame.valid_subcarrier_ratio, 3) if frame else None,
                    "mean_amplitude": _r(feat["mean_amplitude"], 3) if feat else None,
                },
                "features": {
                    "feature_version": config.FEATURE_VERSION,
                    "warmed_up": feat["warmed_up"] if feat else False,
                    "short_rolling_std": _r(feat["short_rolling_std"], 5) if feat else None,
                    "medium_rolling_std": _r(feat["medium_rolling_std"], 5) if feat else None,
                    "long_rolling_std": _r(feat["long_rolling_std"], 5) if feat else None,
                    "short_mad": _r(feat["short_mad"], 5) if feat else None,
                    "temporal_delta": _r(feat["temporal_delta"], 5) if feat else None,
                    "baseline_diff": _r(feat["baseline_diff"], 5) if feat else None,
                    "subcarrier_corr": _r(feat["subcarrier_corr"], 4) if feat else None,
                    "signal_stability": _r(feat["signal_stability"], 4) if feat else None,
                    "signal_quality": _r(feat["signal_quality"], 3) if feat else None,
                },
                "subcarriers": {
                    "amplitudes": [round(float(x), 2) for x in frame.amplitudes.tolist()] if frame else [],
                    "active_mask": [bool(x) for x in frame.active_mask.tolist()] if frame else [],
                },
                **ts_payload,
                "calibration": cal_status,
                "motion": motion_status,
                "recording": self.recorder.status(now_mono=mono_now),
            }
