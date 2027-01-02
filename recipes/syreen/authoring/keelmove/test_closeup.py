import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from keelmove.closeup import crop_regions, encode_arguments, selected_frames


class CloseupContracts(unittest.TestCase):
    def test_crop_regions_are_bounded_and_keep_eyes_and_mouth_distinct(self):
        frame = np.zeros((1200, 1200, 3), dtype=np.uint8)
        crops = crop_regions(frame)
        self.assertEqual(set(crops), {"eyes", "mouth"})
        self.assertIsInstance(crops["eyes"], Image.Image)
        self.assertIsInstance(crops["mouth"], Image.Image)
        self.assertGreater(crops["eyes"].height, 0)
        self.assertGreater(crops["mouth"].height, 0)
        self.assertLess(crops["eyes"].size[0], 1200)
        self.assertLess(crops["mouth"].size[0], 1200)
        with self.assertRaises(ValueError):
            crop_regions(np.zeros((856, 1944, 3), dtype=np.uint8))

    def test_encode_contract_is_full_resolution_24fps_bt709_and_no_overwrite(self):
        args = encode_arguments(Path("003.mp4"), Path("tidalvoice/003.wav"))
        self.assertIn("-n", args)
        self.assertEqual(args[args.index("-s") + 1], "1200x1200")
        self.assertEqual(args[args.index("-framerate") + 1], "24")
        self.assertIn("libx264", args)
        self.assertIn("bt709", args)
        self.assertEqual(args[-1], "003.mp4")

    def test_selections_include_event_neighbors_and_clip_bounds(self):
        for key, count in (("003", 37), ("040", 174)):
            chosen = selected_frames(key, np.linspace(0., 1., count))
            self.assertEqual(chosen, sorted(set(chosen)))
            self.assertTrue(all(0 <= i < count for i in chosen))
            self.assertTrue(any(abs(i - 10) <= 1 for i in chosen) if key == "003"
                            else any(abs(i - 51) <= 1 for i in chosen))
            self.assertGreaterEqual(len(chosen), 5)


if __name__ == "__main__":
    unittest.main()
