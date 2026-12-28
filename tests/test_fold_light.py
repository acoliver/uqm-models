"""Bounded internal fold lighting for the bilateral pinna."""
import unittest

import numpy as np

from human_face import pinna


class FoldLightTests(unittest.TestCase):
    @staticmethod
    def point(u, w, side=1):
        ear = pinna.DEFAULT
        angle = np.deg2rad(ear.tilt_degrees)
        y = ear.center_y + ear.y_radius * u * np.cos(angle) + ear.z_radius * w * np.sin(angle)
        z = ear.center_z - ear.y_radius * u * np.sin(angle) + ear.z_radius * w * np.cos(angle)
        return np.array([side * 72., y, z])

    def test_antihelix_branching_and_scaphal_depth_are_readable_at_both_yaw_signs(self):
        # Stem and branch crests sit beside their valleys; the scapha remains
        # a recessed surface rather than receiving a broad flat fill.
        chart = [(-.12, -.35), (-.12, -.05), (.48, -.30), (.48, -.05),
                 (.25, -.64), (.25, -.30)]
        for yaw in (-90., -32., 32., 90.):
            angle = np.deg2rad(yaw)
            points = np.array([self.point(u, w, side) for side in (-1, 1)
                               for u, w in chart])
            normals = np.array([[side * np.cos(angle), 0., -side * np.sin(angle)]
                                for side in (-1, 1) for _ in chart])
            rgb = np.full((len(points), 3), 120.)
            shaded = pinna.shade(points, normals, rgb, yaw=yaw)
            delta = shaded[:, 0].reshape(2, 6) - 120.
            self.assertTrue(np.all(delta[:, 0] - delta[:, 1] > 24.), delta)
            self.assertTrue(np.all(delta[:, 2] - delta[:, 3] > 8.), delta)
            self.assertTrue(np.all(delta[:, 4] < delta[:, 5] - 3.), delta)
            np.testing.assert_allclose(delta[0], delta[1], atol=1e-9)
            self.assertLess(np.max(np.abs(shaded - rgb)), 44.)

    def test_peripheral_helix_stays_subtle_and_inactive_surfaces_are_unchanged(self):
        points = np.array([
            self.point(.70, -.64), self.point(-.12, -.35),
            self.point(-.12, -.35, -1), [72., 1500., 18.], [105., 1606., 18.],
        ])
        normals = np.tile([1., 0., 0.], (len(points), 1))
        normals[2] = [1., 0., 0.]
        rgb = np.full((len(points), 3), 120.)
        shaded = pinna.shade(points, normals, rgb)
        self.assertLess(abs(shaded[0, 0] - 120.), 12.)
        self.assertGreater(shaded[1, 0] - shaded[0, 0], 12.)
        np.testing.assert_array_equal(shaded[2:], rgb[2:])
        self.assertTrue(np.all((shaded >= 0.) & (shaded <= 255.)))


if __name__ == "__main__":
    unittest.main()
