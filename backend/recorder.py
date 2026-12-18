"""Optional local CSI dataset recording (disabled by default)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Optional

from backend.signal_processor import CSIFrame


class CSIRecorder:
    """Writes genuine CSI frames to local JSONL files under recordings/."""

    def __init__(self, recordings_dir: Path, max_duration_s: float = 300.0) -> None:
        self.recordings_dir = recordings_dir
        self.max_duration_s = max_duration_s
        self.active = False
        self.label = ""
        self.started_at: Optional[float] = None
        self.current_file: Optional[Path] = None
        self._fp = None
        self.frame_count = 0

    def start(self, label: str = "movement", calibration_meta: Optional[dict] = None) -> dict:
        if self.active:
            self.stop()
        safe_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip() or "capture")[:40]
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        path = self.recordings_dir / f"csi_{stamp}_{safe_label}.jsonl"
        self._fp = path.open("w", encoding="utf-8")
        self.started_at = time.time()
        self.active = True
        self.label = safe_label
        self.current_file = path
        self.frame_count = 0

        header = {
            "type": "metadata",
            "label": safe_label,
            "started_at": self.started_at,
            "calibration": calibration_meta or {},
        }
        self._fp.write(json.dumps(header) + "\n")
        self._fp.flush()
        return self.status()

    def write_frame(self, frame: CSIFrame, metrics: dict, motion_state: str) -> None:
        if not self.active or self._fp is None or self.started_at is None:
            return
        if time.time() - self.started_at >= self.max_duration_s:
            self.stop()
            return

        record = {
            "type": "csi",
            "t": round(frame.timestamp_s, 4),
            "seq": frame.seq_id,
            "esp_ts_us": frame.esp_timestamp_us,
            "rssi": frame.rssi,
            "noise_floor": frame.noise_floor,
            "channel": frame.channel,
            "bw": frame.bandwidth,
            "len": frame.payload_len,
            "first_word_invalid": frame.first_word_invalid,
            "mean_amp": metrics.get("mean_amplitude"),
            "rolling_std": metrics.get("rolling_std"),
            "motion_state": motion_state,
            "amplitudes": [round(float(x), 2) for x in frame.amplitudes.tolist()],
        }
        self._fp.write(json.dumps(record) + "\n")
        self.frame_count += 1
        if self.frame_count % 25 == 0:
            self._fp.flush()

    def stop(self) -> dict:
        if self._fp is not None:
            self._fp.flush()
            self._fp.close()
            self._fp = None
        self.active = False
        return self.status()

    def list_files(self) -> list[dict]:
        if not self.recordings_dir.exists():
            return []
        items = []
        for path in sorted(self.recordings_dir.glob("csi_*.jsonl"), reverse=True):
            stat = path.stat()
            items.append({
                "name": path.name,
                "size_bytes": stat.st_size,
                "modified_at": round(stat.st_mtime, 2),
                "active": self.active and self.current_file == path,
            })
        return items

    def delete_file(self, filename: str) -> bool:
        if not re.fullmatch(r"csi_[A-Za-z0-9_.-]+\.jsonl", filename):
            return False
        target = (self.recordings_dir / filename).resolve()
        if target.parent != self.recordings_dir.resolve() or not target.exists():
            return False
        if self.active and self.current_file == target:
            self.stop()
        target.unlink()
        return True

    def status(self) -> dict:
        elapsed = (time.time() - self.started_at) if (self.active and self.started_at) else 0.0
        return {
            "active": self.active,
            "label": self.label if self.active else "",
            "filename": self.current_file.name if (self.active and self.current_file) else None,
            "elapsed_s": round(elapsed, 1),
            "frame_count": self.frame_count,
            "max_duration_s": self.max_duration_s,
            "files": self.list_files(),
        }
