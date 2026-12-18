"""Thread-safe serial reader for genuine ESP32 CSI_DATA streams."""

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
    """Continuously reads genuine ESP32 UART packets into bounded buffers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.port = config.SERIAL_PORT
        self.baudrate = config.SERIAL_BAUDRATE
        self.connection_status = "disconnected"
        self.last_error: Optional[str] = None
        self.connected_since: Optional[float] = None

        self.processor = SignalProcessor(window_len=config.FEATURE_WINDOW_LEN)
        self.calibration = CalibrationManager(config.CALIBRATION_FILE)
        self.detector = MotionDetector(event_maxlen=config.EVENT_LOG_MAXLEN)
        self.recorder = CSIRecorder(config.RECORDINGS_DIR, config.DEFAULT_RECORDING_MAX_DURATION_S)

        self.valid_packets = 0
        self.malformed_lines = 0
        self.dropped_packets = 0
        self._last_seq_id: Optional[int] = None
        self._recent_timestamps: deque[float] = deque(maxlen=400)
        self._last_packet_time: Optional[float] = None
        self._latest_frame: Optional[CSIFrame] = None
        self._latest_metrics: Optional[dict] = None
        self._timeseries: deque[dict] = deque(maxlen=config.TIMESERIES_MAXLEN)
        self._last_ts_push = 0.0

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
        self.recorder.stop()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            ser = None
            try:
                with self._lock:
                    self.connection_status = "connecting"
                ser = serial.Serial(self.port, self.baudrate, timeout=config.SERIAL_TIMEOUT_S)
                # Ensure ESP32 runs normally rather than being held in reset.
                ser.dtr = False
                ser.rts = False
                with self._lock:
                    self.connection_status = "connected"
                    self.last_error = None
                    self.connected_since = time.time()
                    self._last_seq_id = None
                    self.processor.reset()

                while not self._stop_event.is_set():
                    raw = ser.readline()
                    if not raw:
                        self._check_idle()
                        continue
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    now = time.time()
                    if line.startswith("CSI_DATA,"):
                        frame = parse_csi_line(line, now)
                        if frame is None:
                            with self._lock:
                                self.malformed_lines += 1
                            continue
                        self._handle_frame(frame, now)
            except serial.SerialException as exc:
                with self._lock:
                    self.connection_status = "disconnected"
                    self.last_error = str(exc)
                    self.connected_since = None
                time.sleep(config.RECONNECT_DELAY_S)
            except Exception as exc:
                with self._lock:
                    self.connection_status = "error"
                    self.last_error = str(exc)
                    self.connected_since = None
                time.sleep(config.RECONNECT_DELAY_S)
            finally:
                if ser is not None and ser.is_open:
                    ser.close()

    def _check_idle(self) -> None:
        with self._lock:
            self.calibration.check_timeout()
            now = time.time()
            has_fresh = self._last_packet_time is not None and (now - self._last_packet_time) <= config.STALE_DATA_TIMEOUT_S
            if not has_fresh:
                self.detector.update(
                    serial_connected=(self.connection_status == "connected"),
                    has_fresh_data=False,
                    calibrating=self.calibration.active,
                    calibrated=self.calibration.calibrated,
                    rolling_std=None,
                    baseline_diff=None,
                    possible_thr=self.calibration.possible_threshold,
                    motion_thr=self.calibration.motion_threshold,
                    now=now,
                )

    def _handle_frame(self, frame: CSIFrame, now: float) -> None:
        with self._lock:
            self.valid_packets += 1
            if self._last_seq_id is not None and frame.seq_id > self._last_seq_id + 1:
                self.dropped_packets += frame.seq_id - self._last_seq_id - 1
            self._last_seq_id = frame.seq_id
            self._recent_timestamps.append(now)
            self._last_packet_time = now

            metrics = self.processor.process(frame, self.calibration.baseline_profile)
            if self.calibration.active:
                self.calibration.add_sample(
                    metrics["norm_vec"],
                    frame.active_mask,
                    metrics["rolling_std"],
                    metrics["temporal_delta"],
                )

            motion = self.detector.update(
                serial_connected=True,
                has_fresh_data=True,
                calibrating=self.calibration.active,
                calibrated=self.calibration.calibrated,
                rolling_std=metrics["rolling_std"],
                baseline_diff=metrics["baseline_diff"],
                possible_thr=self.calibration.possible_threshold,
                motion_thr=self.calibration.motion_threshold,
                now=now,
            )

            self.recorder.write_frame(frame, metrics, motion["state"])
            self._latest_frame = frame
            self._latest_metrics = metrics

            if now - self._last_ts_push >= (1.0 / config.WS_BROADCAST_HZ):
                self._last_ts_push = now
                self._timeseries.append({
                    "t": round(now, 2),
                    "rssi": frame.rssi,
                    "packet_rate_hz": self._compute_packet_rate(now),
                    "mean_amplitude": metrics["mean_amplitude"],
                    "motion_intensity": motion["intensity"],
                })

    def _compute_packet_rate(self, now: float) -> float:
        recent = [ts for ts in self._recent_timestamps if now - ts <= 2.0]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        if span <= 0.05:
            return 0.0
        return round((len(recent) - 1) / span, 1)

    def get_snapshot(self) -> dict:
        with self._lock:
            now = time.time()
            self.calibration.check_timeout()
            has_fresh = (
                self.connection_status == "connected"
                and self._last_packet_time is not None
                and (now - self._last_packet_time) <= config.STALE_DATA_TIMEOUT_S
            )
            pkt_rate = self._compute_packet_rate(now) if has_fresh else 0.0
            cal_status = self.calibration.status()
            motion_status = self.detector.update(
                serial_connected=(self.connection_status == "connected"),
                has_fresh_data=has_fresh,
                calibrating=self.calibration.active,
                calibrated=self.calibration.calibrated,
                rolling_std=self._latest_metrics["rolling_std"] if (has_fresh and self._latest_metrics) else None,
                baseline_diff=self._latest_metrics["baseline_diff"] if (has_fresh and self._latest_metrics) else None,
                possible_thr=self.calibration.possible_threshold,
                motion_thr=self.calibration.motion_threshold,
                now=now,
            )

            frame = self._latest_frame if has_fresh else None
            metrics = self._latest_metrics if has_fresh else None

            return {
                "timestamp": round(now, 3),
                "connection": {
                    "status": self.connection_status,
                    "port": self.port,
                    "baudrate": self.baudrate,
                    "has_fresh_data": has_fresh,
                    "uptime_s": round(now - self.connected_since, 1) if self.connected_since else None,
                    "last_error": self.last_error,
                },
                "counters": {
                    "valid_packets": self.valid_packets,
                    "malformed_lines": self.malformed_lines,
                    "dropped_packets": self.dropped_packets,
                    "packet_rate_hz": pkt_rate if has_fresh else None,
                },
                "radio": {
                    "rssi": frame.rssi if frame else None,
                    "noise_floor": frame.noise_floor if frame else None,
                    "channel": frame.channel if frame else None,
                    "bandwidth_mhz": (40 if frame.bandwidth == 1 else 20) if frame else None,
                    "payload_len": frame.payload_len if frame else None,
                    "first_word_invalid": frame.first_word_invalid if frame else None,
                    "active_subcarriers": frame.active_subcarriers if frame else None,
                    "mean_amplitude": metrics["mean_amplitude"] if metrics else None,
                },
                "subcarriers": {
                    "amplitudes": [round(float(x), 2) for x in frame.amplitudes.tolist()] if frame else [],
                    "active_mask": [bool(x) for x in frame.active_mask.tolist()] if frame else [],
                },
                "timeseries": list(self._timeseries),
                "calibration": cal_status,
                "motion": motion_status,
                "recording": self.recorder.status(),
            }
