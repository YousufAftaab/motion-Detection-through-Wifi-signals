"""Unit tests for GhostRadar CSI parsing, calibration, and motion state logic."""

import sys
from pathlib import Path
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.calibration import CalibrationManager
from backend.motion_detector import MotionDetector
from backend.signal_processor import SignalProcessor, parse_csi_line


def _sample_csi_line(seq_id: int = 7, val: int = 10, first_word_invalid: int = 1) -> str:
    # Synthetic fixture formatted identically to classic ESP32 csi_recv_router output
    arr = [val] * 128
    arr[0] = 99  # first_word_invalid test value
    payload = ",".join(str(x) for x in arr)
    return (
        f"CSI_DATA,{seq_id},00:11:22:33:44:55,-60,11,1,7,1,0,1,0,1,0,0,-95,0,1,2,"
        f'2751923,0,67,0,128,{first_word_invalid},"[{payload}]"'
    )


class TestCSIParser(unittest.TestCase):
    def test_valid_frame_and_first_word_mask(self) -> None:
        frame = parse_csi_line(_sample_csi_line(seq_id=42, val=10, first_word_invalid=1), 100.0)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.seq_id, 42)
        self.assertEqual(frame.rssi, -60)
        self.assertEqual(frame.amplitudes.shape[0], 64)
        self.assertFalse(bool(frame.active_mask[0]))
        self.assertFalse(bool(frame.active_mask[1]))
        self.assertEqual(frame.active_subcarriers, 62)

    def test_malformed_lines_rejected(self) -> None:
        self.assertIsNone(parse_csi_line("I (100) wifi: connected", 1.0))
        self.assertIsNone(parse_csi_line("CSI_DATA,1,2,3", 1.0))
        self.assertIsNone(parse_csi_line(_sample_csi_line().replace(",128,", ",64,"), 1.0))

    def test_calibration_and_motion_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cal = CalibrationManager(Path(tmp) / "cal.json")
            proc = SignalProcessor(window_len=8)
            det = MotionDetector()

            cal.start(duration_s=5.0)
            for i in range(35):
                f = parse_csi_line(_sample_csi_line(seq_id=i, val=10), 100.0 + i * 0.01)
                m = proc.process(f)
                cal.add_sample(m["norm_vec"], f.active_mask, m["rolling_std"], m["temporal_delta"])
            cal._finalize()

            self.assertTrue(cal.calibrated)
            st = det.update(
                serial_connected=True,
                has_fresh_data=True,
                calibrating=False,
                calibrated=True,
                rolling_std=0.0,
                baseline_diff=0.0,
                possible_thr=cal.possible_threshold,
                motion_thr=cal.motion_threshold,
                now=200.0,
            )
            self.assertEqual(st["state"], "Calm environment")


if __name__ == "__main__":
    unittest.main()
