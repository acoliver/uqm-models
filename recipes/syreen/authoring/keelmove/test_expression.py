import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MHR_REPO = ROOT.parents[1] / "human-lab/commander-mhr/runtime/repo"
sys.path.insert(0, str(MHR_REPO))
from mhr import FACE_EXPRESSION_NAMES

from keelmove import expression


class NativeExpressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.day = np.load(ROOT / "daybreakfit/curve/day-rig.npz", allow_pickle=False)
        cls.bed = np.load(ROOT / "daybreakfit/curve/day-bed.npz", allow_pickle=False)

    def test_native_face_controls_preserve_day_bed_and_support(self):
        neutral = expression.evaluate(self.day, {})
        jaw = expression.evaluate(self.day, {"jawDrop": 1.0})
        blink = expression.evaluate(self.day, {"eyesClosed_L": 1.0, "eyesClosed_R": 1.0})

        np.testing.assert_allclose(neutral["v"], self.bed["v"], atol=1e-4, rtol=0)
        np.testing.assert_array_equal(neutral["state"], self.day["lilt_state"])
        self.assertEqual(neutral["expression_names"], FACE_EXPRESSION_NAMES)
        self.assertEqual(neutral["supports_max_delta_mm"], 0.0)

        self.assertGreater(jaw["jaw_drop_mm"], 0.0)
        self.assertGreater(jaw["mouth_region_displacement_mm"], 0.0)
        self.assertEqual(jaw["supports_max_delta_mm"], 0.0)
        self.assertGreater(blink["orbital_region_displacement_mm"], 0.0)
        self.assertEqual(blink["supports_max_delta_mm"], 0.0)
        self.assertEqual(jaw["state"].shape, self.day["lilt_state"].shape)
        self.assertTrue(np.isfinite(jaw["v"]).all())
        self.assertEqual(jaw["surface_components"], 1)
        self.assertEqual(jaw["separate_teeth_components"], 0)
        self.assertEqual(jaw["separate_oral_cavity_components"], 0)


if __name__ == "__main__":
    unittest.main()
