"""Synthetic unit tests for GhostRadar V2 calibration, motion state machine, and service."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.calibration import CalibrationManager
from backend.motion_detector import MotionDetector
from backend.recorder import CSIRecorder
from backend.serial_reader import CSISerialService
from backend.signal_processor import SignalProcessor, compute_motion_score, parse_csi_line
from tests.test_csi_parser import make_csi_line


def _feed_calm_calibration(
    cal: CalibrationManager,
    proc: SignalProcessor,
    n_frames: int = 120,
    channel: int = 1,
    bandwidth: int = 1,
) -> None:
    cal.start(duration_s=5.0, countdown_s=0.0, expected_rate_hz=20.0, now_mono=10.0)
    for i in range(n_frames):
        mono_t = 10.0 + i * 0.045
        vals = [10 + (i % 2) if (j % 2 == 0) else 10 for j in range(128)]
        f = parse_csi_line(
            make_csi_line(seq_id=i, values=vals, channel=channel, bandwidth=bandwidth),
            1000.0 + i * 0.045,
            mono_t,
        )
        assert f is not None
        feat = proc.process(f)
        cal.add_sample(f, feat, now_mono=mono_t)


class TestV2Engine(unittest.TestCase):
    def test_calibration_failure_preserves_previous_valid_and_checks_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "cal.json"
            cal = CalibrationManager(cal_path, min_packet_rate_hz=10.0)
            proc = SignalProcessor(warmup_min_frames=5)

            _feed_calm_calibration(cal, proc, n_frames=120, channel=1, bandwidth=1)
            self.assertTrue(cal.calibrated)
            self.assertEqual(cal.last_attempt_status, "succeeded")
            saved_pos = cal.possible_threshold

            # Attempt unstable calibration -> rejected, previous calibration preserved!
            cal.start(duration_s=5.0, countdown_s=0.0, expected_rate_hz=20.0, now_mono=50.0)
            for i in range(120):
                mono_t = 50.0 + i * 0.045
                # Inject strong non-uniform subcarrier fluctuations in validation half
                if i > 60:
                    vals = [(40 if (i % 2 == 0 and j % 4 == 0) else 5) for j in range(128)]
                else:
                    vals = [10 for _ in range(128)]
                f = parse_csi_line(make_csi_line(seq_id=200 + i, values=vals), 2000.0 + i * 0.045, mono_t)
                assert f is not None
                feat = proc.process(f)
                cal.add_sample(f, feat, now_mono=mono_t)

            self.assertTrue(cal.calibrated)
            self.assertEqual(cal.possible_threshold, saved_pos)
            self.assertEqual(cal.last_attempt_status, "failed")
            self.assertIsNotNone(cal.last_error)

            # Channel mismatch invalidates compatibility
            self.assertFalse(cal.check_compatibility(channel=6, bandwidth_mhz=40, payload_len=128))
            self.assertIsNotNone(cal.incompatible_reason)
            self.assertTrue(cal.check_compatibility(channel=1, bandwidth_mhz=40, payload_len=128))

            # Reloading corrupted JSON fails cleanly
            cal_path.write_text('{"feature_version": "v1.0"}', encoding="utf-8")
            cal_reloaded = CalibrationManager(cal_path)
            self.assertFalse(cal_reloaded.calibrated)

    def test_motion_state_machine_dwell_interruption_release_deadband_and_monotonic(self) -> None:
        det = MotionDetector(min_signal_quality=0.45, min_possible_s=0.15, min_confirm_s=0.25, release_hold_s=0.80)
        pos_thr = 0.02
        mot_thr = 0.04

        def feat_with(score: float, quality: float = 0.9, warmed: bool = True) -> dict:
            return {"warmed_up": warmed, "short_rolling_std": score, "signal_quality": quality, "baseline_diff": 0.0}

        # Deadband: Uncertain -> Calm even when eff_exit (0.016) < score (0.018) < eff_possible (0.02)
        st = det.update(
            serial_connected=True,
            has_fresh_data=True,
            calibrating=False,
            calibrated=True,
            features=feat_with(0.018),
            possible_thr=pos_thr,
            motion_thr=mot_thr,
            mono_now=10.0,
            wall_now=5000.0,
        )
        self.assertEqual(st["state"], "Calm environment")

        # Interrupted confirmation: high spike at 10.10, drops at 10.20 (< 0.25s), spikes again at 10.30
        det.update(serial_connected=True, has_fresh_data=True, calibrating=False, calibrated=True,
                   features=feat_with(0.05), possible_thr=pos_thr, motion_thr=mot_thr, mono_now=10.10, wall_now=5001.0)
        det.update(serial_connected=True, has_fresh_data=True, calibrating=False, calibrated=True,
                   features=feat_with(0.025), possible_thr=pos_thr, motion_thr=mot_thr, mono_now=10.20, wall_now=5002.0)
        # Timer reset; 0.10s into new spike is NOT confirmed Motion detected yet
        st = det.update(serial_connected=True, has_fresh_data=True, calibrating=False, calibrated=True,
                        features=feat_with(0.05), possible_thr=pos_thr, motion_thr=mot_thr, mono_now=10.30, wall_now=5003.0)
        self.assertNotEqual(st["state"], "Motion detected")

        # Sustained >= 0.25s confirms Motion detected (even if wall clock steps backwards!)
        st = det.update(serial_connected=True, has_fresh_data=True, calibrating=False, calibrated=True,
                        features=feat_with(0.05), possible_thr=pos_thr, motion_thr=mot_thr, mono_now=10.56, wall_now=4999.0)
        self.assertEqual(st["state"], "Motion detected")

        # Release hold: must remain below eff_exit (0.016) for 0.80s
        st = det.update(serial_connected=True, has_fresh_data=True, calibrating=False, calibrated=True,
                        features=feat_with(0.010), possible_thr=pos_thr, motion_thr=mot_thr, mono_now=10.60, wall_now=5004.0)
        self.assertEqual(st["state"], "Motion detected")
        st = det.update(serial_connected=True, has_fresh_data=True, calibrating=False, calibrated=True,
                        features=feat_with(0.010), possible_thr=pos_thr, motion_thr=mot_thr, mono_now=11.45, wall_now=5005.0)
        self.assertEqual(st["state"], "Calm environment")

        # Low signal quality forces Uncertain detection
        st = det.update(serial_connected=True, has_fresh_data=True, calibrating=False, calibrated=True,
                        features=feat_with(0.005, quality=0.20), possible_thr=pos_thr, motion_thr=mot_thr, mono_now=11.50, wall_now=5006.0)
        self.assertEqual(st["state"], "Uncertain detection")
        self.assertIn("Low signal quality", st["uncertain_reason"])

        # Disconnected
        st = det.update(serial_connected=False, has_fresh_data=False, calibrating=False, calibrated=True,
                        features=None, possible_thr=pos_thr, motion_thr=mot_thr, mono_now=11.60, wall_now=5007.0)
        self.assertEqual(st["state"], "Sensor disconnected")

    def test_snapshot_readonly_reconnection_and_stale_stream(self) -> None:
        svc = CSISerialService()
        # Reject calibration/recording when disconnected/stale
        with self.assertRaises(ValueError):
            svc.start_calibration(30.0, 5.0)
        with self.assertRaises(ValueError):
            svc.start_recording("empty_room", 5.0, 30.0)

        # Simulate connected stream feeding a calibrated detector
        svc.connection_status = "connected"
        svc.calibration.calibrated = True
        svc.calibration.possible_threshold = 0.02
        svc.calibration.motion_threshold = 0.04
        svc.calibration.channel = 1
        svc.calibration.bandwidth_mhz = 40
        svc.calibration.payload_len = 128

        for i in range(12):
            mono_t = 100.0 + i * 0.01
            vals = [10 + ((i % 2) * 5 if j == 10 else 0) for j in range(128)]
            f = parse_csi_line(make_csi_line(seq_id=i, values=vals), 2000.0 + i * 0.01, mono_t)
            assert f is not None
            svc._handle_frame(f, mono_t, 2000.0 + i * 0.01)

        # Repeated get_snapshot() calls must NOT advance confirmation timers or mutate detector state
        prev_state = svc.detector.state
        prev_above = svc.detector._above_motion_since
        s1 = svc.get_snapshot()
        s2 = svc.get_snapshot()
        self.assertEqual(s1["motion"]["state"], prev_state)
        self.assertEqual(s2["motion"]["state"], prev_state)
        self.assertEqual(svc.detector._above_motion_since, prev_above)

        # Stale stream detection transitions independently of dashboard clients
        svc._last_packet_mono = 1.0
        svc._check_idle()
        self.assertEqual(svc.detector.state, "Waiting for data")

        # Disconnect clears stale state and resets session
        svc._on_disconnect("disconnected", "USB unplugged")
        self.assertEqual(svc.detector.state, "Sensor disconnected")

    def test_recorder_countdown_queue_overflow_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = CSIRecorder(Path(tmp), queue_maxlen=5)
            rec.start(label="empty_room", countdown_s=2.0, duration_s=10.0, now_mono=10.0)
            self.assertEqual(rec.phase, "countdown")

            f = parse_csi_line(make_csi_line(seq_id=1), 1000.0, 10.5)
            assert f is not None
            feat = {"signal_quality": 0.9, "motion_score": 0.01, "short_rolling_std": 0.01}
            # During countdown, frames are NOT recorded
            rec.enqueue_frame(f, feat, "Calm environment")
            self.assertEqual(rec.frame_count, 0)

            # After countdown expires, frames are recorded via bounded queue
            for i in range(10):
                f2 = parse_csi_line(make_csi_line(seq_id=2 + i), 1002.5 + i * 0.01, 12.5 + i * 0.01)
                assert f2 is not None
                rec.enqueue_frame(f2, feat, "Calm environment")
            status = rec.stop(reason="test_done", now_mono=13.0)
            self.assertFalse(status["active"])
            files = list(Path(tmp).glob("csi_*.jsonl"))
            self.assertEqual(len(files), 1)
            lines = files[0].read_text(encoding="utf-8").strip().splitlines()
            meta = json.loads(lines[0])
            summary = json.loads(lines[-1])
            self.assertEqual(meta["label"], "empty_room")
            self.assertEqual(summary["type"], "summary")
            self.assertGreaterEqual(summary["packet_count"], 1)


if __name__ == "__main__":
    unittest.main()
