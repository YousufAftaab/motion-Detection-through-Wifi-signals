"""Synthetic unit tests for GhostRadar V2 CSI parsing and signal processing."""

import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.signal_processor import SignalProcessor, compute_motion_score, parse_csi_line


def make_csi_line(
    seq_id: int = 1,
    values: list[int] | None = None,
    payload_len: int = 128,
    first_word_invalid: int = 1,
    channel: int = 1,
    bandwidth: int = 1,
    rssi: int = -60,
    noise_floor: int = -95,
) -> str:
    """Explicitly synthetic CSI_DATA test fixture (not real hardware output)."""
    if values is None:
        values = [10 if (i % 4 != 0) else 12 for i in range(payload_len)]
    payload = ",".join(str(x) for x in values)
    return (
        f"CSI_DATA,{seq_id},00:11:22:33:44:55,{rssi},11,1,7,{bandwidth},0,1,0,1,0,0,"
        f'{noise_floor},0,{channel},2,2751923,0,67,0,{payload_len},{first_word_invalid},"[{payload}]"'
    )


class TestCSIParserAndSignalProcessor(unittest.TestCase):
    def test_valid_frame_iq_and_first_word_masking(self) -> None:
        vals = [10] * 128
        vals[0] = 127
        vals[1] = -128
        frame = parse_csi_line(make_csi_line(seq_id=42, values=vals, first_word_invalid=1), 100.0, 10.0)
        self.assertIsNotNone(frame)
        assert frame is not None
        self.assertEqual(frame.seq_id, 42)
        self.assertEqual(frame.iq.shape, (64, 2))
        self.assertFalse(bool(frame.active_mask[0]))
        self.assertFalse(bool(frame.active_mask[1]))
        self.assertEqual(frame.active_subcarriers, 62)

        frame_unmasked = parse_csi_line(make_csi_line(seq_id=43, values=vals, first_word_invalid=0), 100.1, 10.1)
        assert frame_unmasked is not None
        self.assertTrue(bool(frame_unmasked.active_mask[0]))
        self.assertEqual(frame_unmasked.active_subcarriers, 64)

    def test_reject_invalid_signed_csi_values(self) -> None:
        vals_high = [10] * 128
        vals_high[10] = 128
        self.assertIsNone(parse_csi_line(make_csi_line(values=vals_high), 1.0, 1.0))

        vals_low = [10] * 128
        vals_low[10] = -129
        self.assertIsNone(parse_csi_line(make_csi_line(values=vals_low), 1.0, 1.0))

    def test_reject_incorrect_payload_lengths(self) -> None:
        self.assertIsNone(parse_csi_line(make_csi_line(values=[10] * 126, payload_len=128), 1.0, 1.0))
        self.assertIsNone(parse_csi_line(make_csi_line(values=[10] * 127, payload_len=127), 1.0, 1.0))
        self.assertIsNone(parse_csi_line(make_csi_line(values=[10, 10], payload_len=2), 1.0, 1.0))
        self.assertIsNone(parse_csi_line(make_csi_line(values=[], payload_len=0), 1.0, 1.0))

    def test_reject_corrupted_payloads(self) -> None:
        self.assertIsNone(parse_csi_line("I (100) wifi: connected", 1.0, 1.0))
        self.assertIsNone(parse_csi_line("CSI_DATA,1,2,3", 1.0, 1.0))
        bad_token_line = make_csi_line().replace("10,12,10", "10,bad,10", 1)
        self.assertIsNone(parse_csi_line(bad_token_line, 1.0, 1.0))
        missing_bracket = make_csi_line()[:-2]
        self.assertIsNone(parse_csi_line(missing_bracket, 1.0, 1.0))

    def test_warmup_and_intermittently_invalid_subcarriers(self) -> None:
        proc = SignalProcessor(min_validity_ratio=0.5, warmup_min_frames=8)
        for i in range(10):
            vals = [10] * 128
            # Subcarrier 10 (bytes 20,21) drops to 0 in 2 out of 10 frames (80% valid >= 50%)
            if i in (2, 5):
                vals[20] = 0
                vals[21] = 0
            f = parse_csi_line(make_csi_line(seq_id=i, values=vals), 100.0 + i * 0.01, 10.0 + i * 0.01)
            assert f is not None
            feat = proc.process(f)
            if i < 7:
                self.assertFalse(feat["warmed_up"])
                self.assertIsNone(compute_motion_score(feat))
            else:
                self.assertTrue(feat["warmed_up"])
                self.assertIsNotNone(compute_motion_score(feat))
                # Subcarrier 10 remains included (62 active subcarriers >= 50% ratio)
                self.assertEqual(feat["qualifying_subcarriers"], 62)

    def test_previous_frame_mask_mismatch_and_gap_reset(self) -> None:
        proc = SignalProcessor(warmup_min_frames=4, gap_reset_threshold=3)
        vals_a = [10] * 128
        vals_b = [10] * 128
        vals_b[10] = 0
        vals_b[11] = 0  # Subcarrier 5 becomes zero on frame 2

        f1 = parse_csi_line(make_csi_line(seq_id=0, values=vals_a), 100.0, 10.0)
        f2 = parse_csi_line(make_csi_line(seq_id=1, values=vals_b), 100.01, 10.01)
        assert f1 is not None and f2 is not None
        proc.process(f1)
        feat2 = proc.process(f2)
        self.assertAlmostEqual(feat2["temporal_delta"], 0.0, places=5)

        # Trigger packet gap (> 3) -> window resets cleanly
        f_gap = parse_csi_line(make_csi_line(seq_id=20, values=vals_a), 100.2, 10.2)
        assert f_gap is not None
        feat_gap = proc.process(f_gap)
        self.assertTrue(feat_gap["gap_reset"])
        self.assertFalse(feat_gap["warmed_up"])
        self.assertEqual(proc.window_resets, 1)


if __name__ == "__main__":
    unittest.main()
