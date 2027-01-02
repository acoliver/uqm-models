from pathlib import Path
import tempfile
import unittest

import numpy as np

from keelmove import perform


class PerformanceExportTests(unittest.TestCase):
    def test_destination_is_fresh_relative_expression_study_child(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / ".scratch") as root:
            base = Path(root) / "expression-study"
            base.mkdir()
            destination = perform.resolve_destination(base, "private-run")
            self.assertEqual(destination, base / "private-run")
            perform.resolve_destination(base, "private-run", create=True)
            with self.assertRaises(FileExistsError):
                perform.resolve_destination(base, "private-run", create=True)
            for unsafe in ("../outside", "/absolute", "", "."):
                with self.assertRaises(ValueError):
                    perform.resolve_destination(base, unsafe)

    def test_audio_alignment_reports_offset_and_rejects_unaligned_signal(self):
        source = np.array([0.2, -0.7, 0.4, 0.9, -0.1, 0.3], dtype=np.float32)
        lag, correlation = perform.audio_alignment(source, source.copy())
        self.assertEqual(lag, 0)
        self.assertAlmostEqual(correlation, 1.0)
        shifted = np.r_[np.zeros(2, dtype=np.float32), source]
        lag, correlation = perform.audio_alignment(source, shifted)
        self.assertEqual(lag, 2)
        self.assertAlmostEqual(correlation, 1.0)

    def test_frame_validation_checks_rate_count_duration_and_continuity(self):
        self.assertTrue(perform.validate_video_metrics(
            frame_count=37, fps=24.0, duration=37 / 24, frame_mae=[1.0] * 36,
            expected_frames=37,
        ))
        with self.assertRaisesRegex(ValueError, "frame count"):
            perform.validate_video_metrics(36, 24.0, 1.5, [1.0] * 35, expected_frames=37)
        with self.assertRaisesRegex(ValueError, "continuity"):
            perform.validate_video_metrics(37, 24.0, 37 / 24, [1.0] * 35 + [100.0], expected_frames=37)

    def test_filmstrip_covers_every_decoded_frame_in_reviewable_sheets(self):
        self.assertEqual(perform.filmstrip_groups(37), [list(range(37))])
        sizes = [len(group) for group in perform.filmstrip_groups(174)]
        self.assertEqual(sizes, [35, 35, 35, 35, 34])
        expected = [list(range(a, a + size)) for a, size in zip([0, 35, 70, 105, 140], sizes)]
        self.assertEqual(perform.filmstrip_groups(174), expected)
        for group in perform.filmstrip_groups(174):
            self.assertGreaterEqual(len(group), 24)
            self.assertLessEqual(len(group), 40)

    def test_cli_limits_destinations_to_expression_study_and_declares_delivery_settings(self):
        self.assertEqual(perform.DELIVERIES, {"003": 37, "040": 174})
        self.assertEqual(perform.OUTPUT_SIZE, (1458, 642))
        self.assertEqual(perform.INPUT_SIZE, (1944, 856))
        args = perform.ffmpeg_encode_arguments(Path("clip.mp4"))
        self.assertIn("libx264", args)
        self.assertIn("format=yuv420p", args[args.index("-vf") + 1])
        self.assertIn("bt709", args[args.index("-vf") + 1])
        self.assertEqual(args[args.index("-crf") + 1], "14")
        self.assertEqual(args[args.index("-movflags") + 1], "+faststart")
        # Keep the full original performance past the last whole video frame.
        self.assertNotIn("-shortest", args)
        self.assertEqual(args[args.index("-ar") + 1], "44100")
        self.assertEqual(args[args.index("-ac") + 1], "1")
        self.assertEqual(args[-1], "clip.mp4")


if __name__ == "__main__":
    unittest.main()
