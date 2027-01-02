from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from keelmove import playcheck


class PlaybackCheckTests(unittest.TestCase):
    def test_presentation_timestamps_reject_missing_or_duplicate_frames(self):
        self.assertEqual(playcheck.validate_presentation_timestamps([0.0, 1 / 24, 2 / 24]), 3)
        with self.assertRaisesRegex(ValueError, "missing"):
            playcheck.validate_presentation_timestamps([0.0, 1 / 24, 3 / 24])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            playcheck.validate_presentation_timestamps([0.0, 1 / 24, 1 / 24])

    def test_exact_delivery_counts_and_view_resolutions_are_enforced(self):
        showinfo = "n: 0 pts: 0 pts_time:0 pos:0 fmt:yuv420p sar:1/1 s:1458x642 i:P"
        self.assertEqual(playcheck.SIZE_PATTERN.findall(showinfo), [("1458", "642")])
        self.assertEqual(playcheck.validate_delivery("003", 37, "seated"), (1458, 642))
        self.assertEqual(playcheck.validate_delivery("040", 174, "portrait"), (1200, 1200))
        for key, count, view in (("003", 36, "seated"), ("040", 173, "portrait")):
            with self.assertRaisesRegex(ValueError, "frame count"):
                playcheck.validate_delivery(key, count, view)
        with self.assertRaisesRegex(ValueError, "resolution"):
            playcheck.validate_resolution((1458, 642), "portrait")

    def test_scores_must_be_finite_and_audio_alignment_must_pass(self):
        self.assertTrue(playcheck.validate_scores(audio_lag=0, correlation=0.99))
        for lag, corr in ((float("nan"), .99), (0, float("inf"))):
            with self.assertRaisesRegex(ValueError, "finite"):
                playcheck.validate_scores(lag, corr)
        with self.assertRaisesRegex(ValueError, "alignment"):
            playcheck.validate_audio_alignment(2, .99)
        with self.assertRaisesRegex(ValueError, "alignment"):
            playcheck.validate_audio_alignment(0, .89)

    def test_selected_frame_sets_are_exact_and_crops_follow_view_dimensions(self):
        self.assertEqual(playcheck.selected_frames("003"), list(range(13, 19)))
        self.assertEqual(playcheck.selected_frames("040"),
                         list(range(24, 30)) + [51, 93, 136] + list(range(158, 165)))
        wide = np.zeros((642, 1458, 3), dtype=np.uint8)
        portrait = np.zeros((1200, 1200, 3), dtype=np.uint8)
        self.assertEqual(playcheck.face_crop(wide, "seated").size, (234, 260))
        self.assertEqual(playcheck.face_crop(portrait, "portrait").size, (600, 600))
        with self.assertRaisesRegex(ValueError, "resolution"):
            playcheck.face_crop(wide, "portrait")

    def test_review_is_one_compact_contact_sheet_and_refuses_overwrite(self):
        frames = {index: np.full((40, 60, 3), index, dtype=np.uint8)
                  for index in playcheck.selected_frames("003")}
        reviews = [("003", frames)]
        with patch.object(playcheck, "face_crop", side_effect=lambda frame, view: Image.fromarray(frame)):
            with patch.object(playcheck.Image.Image, "save") as save:
                playcheck.write_review(reviews, "seated", "unused.jpg")
                save.assert_called_once()
        with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
            playcheck.ensure_new_output("existing.jpg", exists=True)


if __name__ == "__main__":
    unittest.main()
