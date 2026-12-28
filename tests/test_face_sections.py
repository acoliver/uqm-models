import unittest
from pathlib import Path
import numpy as np
from PIL import Image

from human_face import landmark_report as report


class Sections(unittest.TestCase):
    def test_fixed_level_taper_is_interpolated(self):
        points = np.zeros((478, 2))
        for i, j, y, half in zip(report.LEFT_JAW, report.RIGHT_JAW, range(7), range(7, 0, -1)):
            points[i] = [1-half, y]
            points[j] = [half-1, y]
        self.assertAlmostEqual(report.jaw_width(points, 2.5), 7.)
        with self.assertRaises(ValueError):
            report.jaw_width(points, 8)

    def test_contrast_uses_d65_and_signed_local_differences(self):
        image = Image.new('RGB', (30, 30), 'white')
        image.paste('red', (0, 0, 15, 15))
        lab = report.patch_delta(image, [[7,7]], [[22,22]], radius=2)
        np.testing.assert_allclose(lab, [-46.76, 80.09, 67.20], atol=.08)
        np.testing.assert_allclose(report.patch_delta(image, [[7,7]], [[7,7],[22,22]], 2), lab/2)
        for point in [[0,0],[30,29]]:
            with self.assertRaises(ValueError):
                report.patch_delta(image, [point], [[7,7]], 2)

    def test_front_buttons_and_no_hidden_picking(self):
        html = Path(report.__file__).with_name('landmark_view.html').read_text()
        for region in ('brows','chin','cheeks'):
            self.assertIn('data-zoom="'+region+'"',html)
        self.assertIn('if (cleanComparison) return;', html)
