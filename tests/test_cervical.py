import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from human_face.cervical import COMMANDER, Profile, field


class CervicalFieldTests(unittest.TestCase):
    def test_profile_exposes_named_neck_and_jaw_landmarks(self):
        self.assertIsInstance(COMMANDER, Profile)
        self.assertEqual(COMMANDER.mastoid, (66.0, 1531.0, 25.0))
        self.assertLess(COMMANDER.sternoclavicular[1], COMMANDER.mastoid[1])
        self.assertEqual(COMMANDER.sternoclavicular, (34.0, 1455.0, 9.0))
        self.assertEqual(COMMANDER.jaw_corner, (61.0, 1540.0, 69.0))

    def test_coupled_section_field_widens_neck_and_tapers_anterior_jaw(self):
        vertices = np.array([
            [56.0, 1518.0, 15.0], [60.0, 1530.0, 18.0],
            [65.0, 1540.0, 22.0], [61.0, 1535.0, 69.0],
            [-61.0, 1535.0, 69.0],             [90.0, 1548.0, 70.0],

        ])
        active, displacement = field(vertices)
        self.assertEqual(active.shape, (len(vertices),))
        self.assertEqual(displacement.shape, vertices.shape)
        self.assertTrue(np.isfinite(displacement).all())
        self.assertTrue(np.all(displacement[:3, 0] > 0.0))
        self.assertLess(displacement[3, 0], 0.0)
        self.assertGreater(displacement[4, 0], 0.0)
        self.assertFalse(active[5])
        np.testing.assert_array_equal(displacement[5], 0.0)

    def test_field_preserves_centerline_chin_eyes_and_outside_band(self):
        vertices = np.array([
            [0.0, 1530.0, -30.0], [0.0, 1550.0, 70.0],
            [32.0, 1625.0, 110.0], [90.0, 1530.0, 15.0],
            [40.0, 1480.0, 15.0], [40.0, 1520.0, 45.0],
        ])
        active, displacement = field(vertices)
        np.testing.assert_array_equal(active, np.zeros(len(vertices), dtype=bool))
        np.testing.assert_array_equal(displacement, np.zeros_like(vertices))

    def test_insertion_continues_below_angle_without_a_short_bulge(self):
        ys = np.arange(1495.,1556.)
        v = np.column_stack((np.full_like(ys,57.),ys,np.full_like(ys,16.)))
        dx = field(v)[1][:,0]
        self.assertGreater(dx[15],3.)
        self.assertLess(abs(np.diff(dx)).max(),.6)
        self.assertLess(dx.max(),9.)

    def test_section_profile_is_smooth_and_bilateral(self):
        y = np.linspace(1510.0, 1545.0, 71)
        right = np.column_stack((np.full_like(y, 60.0), y, 18.0 + 0.12 * (y - 1510.0)))
        left = right.copy()
        left[:, 0] *= -1
        active_r, delta_r = field(right)
        active_l, delta_l = field(left)
        self.assertTrue(active_r[12:-12].all())
        self.assertTrue(active_l[12:-12].all())
        np.testing.assert_allclose(delta_r[:, 0], -delta_l[:, 0], atol=1e-12)
        self.assertLess(np.max(np.abs(np.diff(delta_r[:, 0], n=2))), 0.5)

    def test_field_validates_vertex_shape_and_finiteness(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            field(np.zeros((2, 2)))
        with self.assertRaisesRegex(ValueError, "finite"):
            field(np.array([[np.nan, 1530.0, 10.0]]))


if __name__ == "__main__":
    unittest.main()
