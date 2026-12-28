import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from human_face.cervical import COMMANDER, Profile, field


class CervicalFieldTests(unittest.TestCase):
    def test_profile_keeps_legacy_positional_order_through_jaw_taper(self):
        # Positional contract of the first section fit (d5bfd5a).
        jaw = (62., 1544., 71.)
        stations = ((1485., 0.), (1516., .8), (1540., 0.))
        profile = Profile((66.,1531.,25.), (34.,1455.,9.), jaw, stations, 7., 8.)
        self.assertEqual(profile.jaw_corner, jaw)
        self.assertEqual(profile.section_profile, stations)
        self.assertEqual(profile.neck_width, 7.0)
        self.assertEqual(profile.jaw_taper, 8.0)

    def test_profile_exposes_named_neck_and_jaw_landmarks(self):
        self.assertIsInstance(COMMANDER, Profile)
        self.assertEqual(COMMANDER.mastoid, (66.0, 1531.0, 25.0))
        self.assertLess(COMMANDER.sternoclavicular[1], COMMANDER.mastoid[1])
        self.assertEqual(COMMANDER.sternoclavicular, (34.0, 1455.0, 9.0))
        self.assertTrue(COMMANDER.jaw_section_profile)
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

    def test_shoulderward_insertion_is_broad_and_does_not_peak_at_1515(self):
        ys = np.array([1495., 1502., 1508., 1512., 1515., 1518., 1522.])
        points = np.column_stack((np.full_like(ys, 57.), ys, np.full_like(ys, 16.)))
        dx = field(points)[1][:, 0]
        self.assertGreater(dx[1], 0.0)
        self.assertGreater(dx[2], dx[1])
        self.assertGreaterEqual(dx[3], dx[2])
        self.assertGreaterEqual(dx[4], dx[3])
        self.assertGreaterEqual(dx[5], dx[4])
        self.assertLessEqual(dx[4] - dx[3], 0.35)

    def test_neck_profile_fills_transition_without_a_1516_hump(self):
        stations = dict(COMMANDER.section_profile)
        self.assertAlmostEqual(stations[1495.0], 0.45)
        self.assertAlmostEqual(stations[1516.0], 0.56)
        self.assertAlmostEqual(stations[1530.0], 1.0)
        points = np.array([[57., y, 16.] for y in (1495., 1505., 1516., 1523., 1530.)])
        dx = field(points)[1][:, 0]
        self.assertTrue(np.all(np.diff(dx) > 0.0))
        heights = np.arange(1480., 1506.)
        lateral = np.column_stack((np.full_like(heights, 57.), heights, np.full_like(heights, 16.)))
        self.assertLess(np.max(np.abs(np.diff(field(lateral)[1][:, 0]))), .4)

    def test_opt_in_lateral_relief_softens_only_lower_neck_contour(self):
        points = np.array([
            [57.0, 1520.0, 16.0], [-57.0, 1520.0, 16.0],
            [57.0, 1510.0, 16.0], [57.0, 1545.0, 16.0],
            [64.0, 1475.0, 16.0], [57.0, 1520.0, -20.0],
        ])
        _, defaults = field(points)
        _, explicitly_default = field(points, replace(COMMANDER, lower_neck_relief=0.0))
        np.testing.assert_array_equal(explicitly_default, defaults)

        relieved = replace(COMMANDER, lower_neck_relief=2.0)
        active, corrected = field(points, relieved)
        self.assertTrue(active[:3].all())
        self.assertLess(corrected[0, 0] - defaults[0, 0], -1.0)
        self.assertGreater(corrected[1, 0] - defaults[1, 0], 1.0)
        self.assertLess(abs(corrected[0, 0] + corrected[1, 0]), 1e-12)
        self.assertLess(abs(corrected[2, 0] - defaults[2, 0]), abs(corrected[0, 0] - defaults[0, 0]))
        np.testing.assert_array_equal(corrected[3:], defaults[3:])

    def test_neck_and_jaw_section_interpolants_have_zero_slope_endpoints(self):
        from human_face.cervical import _section_interpolator

        for sections in (COMMANDER.section_profile, COMMANDER.jaw_section_profile):
            spline = _section_interpolator(sections)
            ys = np.asarray(sections, dtype=float)[:, 0]
            self.assertAlmostEqual(float(spline.derivative()(ys[0])), 0.0, places=10)
            self.assertAlmostEqual(float(spline.derivative()(ys[-1])), 0.0, places=10)

    def test_lateral_gonion_taper_does_not_move_midline_or_chin(self):
        points = np.array([[61., 1544., 62.], [-61., 1544., 62.],
                           [0., 1544., 62.], [0., 1534., 20.]])
        active, delta = field(points)
        self.assertTrue(active[:2].all())
        self.assertLess(delta[0, 0], 0.0)
        self.assertGreater(delta[1, 0], 0.0)
        np.testing.assert_array_equal(delta[2:], 0.0)

    def test_jaw_reduction_reaches_lateral_ramus_across_relaxed_section(self):
        ys = np.array([1535., 1540., 1550., 1560.])
        zs = np.array([35., 45., 55., 65.])
        points = np.array([[side * 61., y, z]
                           for side in (-1., 1.) for y in ys for z in zs])
        active, delta = field(points)
        self.assertTrue(active.all())
        right_reduction = -delta[len(points) // 2:, 0].reshape(len(ys), len(zs))
        left_reduction = delta[:len(points) // 2, 0].reshape(len(ys), len(zs))
        np.testing.assert_allclose(right_reduction, left_reduction, atol=1e-12)
        self.assertGreater(right_reduction[1, 1], 1.5)
        self.assertGreater(right_reduction[2, 1], 3.5)
        self.assertGreater(right_reduction[3, 1], 0.0)
        self.assertLess(np.max(np.abs(np.diff(right_reduction, axis=0))), 4.2)
        self.assertLess(np.max(np.abs(np.diff(right_reduction, axis=1))), 5.0)

    def test_jaw_reduction_is_profile_parameterized_and_preserves_guard(self):
        points = np.array([[61., 1550., 45.], [40., 1520., 45.],
                           [0., 1550., 45.], [61., 1550., 110.]])
        _, normal = field(points)
        _, disabled = field(points, Profile(jaw_taper=0.0))
        self.assertLess(normal[0, 0], 0.0)
        np.testing.assert_array_equal(disabled, np.zeros_like(disabled))
        np.testing.assert_array_equal(normal[1:], 0.0)

    def test_jaw_corner_anchors_smooth_depth_taper_through_z96(self):
        points = np.array([[53., 1540., z] for z in (60., 69., 75., 84., 92., 96., 100.)])
        active, delta = field(points)
        self.assertTrue(active[:5].all())
        self.assertFalse(active[5:].any())
        self.assertLess(delta[2, 0], -2.0)
        self.assertLess(delta[4, 0], 0.0)
        self.assertAlmostEqual(delta[5, 0], 0.0, places=12)
        self.assertAlmostEqual(delta[6, 0], 0.0, places=12)
        moved = Profile(jaw_corner=(61.0, 1544.0, 77.0))
        moved_delta = field(points, moved)[1]
        self.assertFalse(np.allclose(delta, moved_delta))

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
