import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from human_face.station_uniform import dress


class StationUniform(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / 'characters/races/commander/hero.png'
        with Image.open(source) as art:
            cls.painting = np.array(art.convert('RGB'))
        cls.base = np.full((720, 1280, 3), 87, dtype=np.uint8)
        cls.frame = dress(cls.base, cls.painting)

    def test_only_waist_changes(self):
        self.assertTrue((self.base == 87).all())
        self.assertEqual(self.frame.dtype, self.base.dtype)
        self.assertEqual(self.frame.shape, self.base.shape)
        self.assertTrue((self.frame[:605] == 87).all())
        self.assertTrue((self.frame[:, :470] == 87).all())
        self.assertTrue((self.frame[:, 810:] == 87).all())

    def test_clasp_loops_and_trousers_survive(self):
        grey = self.frame.mean(axis=2)
        self.assertGreater(grey[627:672, 612:676].max(), 135)
        for belt, loop in [(580, 554), (715, 701)]:
            leather = grey[642:656, belt-3:belt+3].mean()
            self.assertLess(leather, 32)
            self.assertGreater(grey[642:656, loop-3:loop+3].mean(), leather + 7)
            self.assertGreater(grey[680:720, belt-3:belt+3].mean(), leather + 10)
        # The pocket catches a few bright threads. Test coverage directly.
        black = dress(np.zeros_like(self.base), self.painting)
        np.testing.assert_array_equal(self.frame[681:, 525:750], black[681:, 525:750])
        self.assertLess(np.percentile(grey[681:, 525:750], 99), 65)

    def test_reject_incompatible_views(self):
        for view, painting in [(self.base[1:], self.painting), (self.base, self.painting[:, 1:]),
                               (self.base.astype(float), self.painting)]:
            with self.assertRaises(ValueError):
                dress(view, painting)
