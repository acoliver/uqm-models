import dataclasses
import unittest

import numpy as np

from human_face import orbital_planes


class OrbitalPlanesTests(unittest.TestCase):
    def test_controls_are_frozen_and_commander_is_opt_in(self):
        self.assertEqual(orbital_planes.OrbitalPlanes(),
                         orbital_planes.OrbitalPlanes(0., 0., 0.))
        self.assertEqual(orbital_planes.COMMANDER,
                         orbital_planes.OrbitalPlanes(1., 1., 1.))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            orbital_planes.COMMANDER.brow = 0.

    def test_brow_remap_after_real_registration(self):
        from human_face.orbit_material import anatomical_eye_uv
        y = np.linspace(1631., 1660., 291)
        for x in (12., 32., 45.):
            p = np.column_stack((np.full_like(y, x), y, np.full_like(y, 132.)))
            uv = anatomical_eye_uv(p, 0.)
            source = uv.copy()
            shaped = orbital_planes.shape_uv(
                p, uv, np.ones(len(p)), 0., orbital_planes.COMMANDER)
            np.testing.assert_array_equal(source, uv)
            np.testing.assert_array_equal(source[:, 0], shaped[:, 0])
            self.assertTrue(np.all(np.diff(shaped[:, 1]) < 0.))
            if x == 12.:
                self.assertGreater(shaped[90, 1]-uv[90, 1], .5)
            if x == 32.:
                self.assertLess(shaped[90, 1]-uv[90, 1], -1.)

    def test_compress_brow_contrast_and_preserve_aperture(self):
        p = np.array([[32., y, 120.] for y in (1640, 1640, 1620, 1630)])
        rgb = np.array([[24., 12., 8.], [210., 152., 98.]]*2)
        n = np.tile([0., 0., 1.], (4, 1))
        for yaw in (0., 32., 55., 90.):
            c = orbital_planes.shade(p, n, np.ones(4), yaw, rgb, orbital_planes.COMMANDER)
            np.testing.assert_array_equal(c[2:], rgb[2:])
            if yaw < 55.:
                self.assertGreater(c[0, 1], rgb[0, 1])
                self.assertLess(c[1, 1], rgb[1, 1])
            else:
                np.testing.assert_array_equal(c, rgb)

    def test_directional_brow_detail_has_local_variation(self):
        x = np.linspace(26., 38., 120)
        p = np.column_stack((x, x*0+1640, x*0+130))
        rgb = np.tile([38., 19., 10.], (len(x), 1))
        n = np.tile([0., 0., 1.], (len(x), 1))
        c = orbital_planes.shade(p, n, np.ones(len(p)), 0., rgb, orbital_planes.COMMANDER)
        self.assertGreater(np.ptp(c[:, 0]), 4.)
        self.assertLess(np.abs(np.diff(c[:, 0])).max(), 6.)
        self.assertLess(c[:, 0].mean(), 54.)

    def test_transitional_planes(self):
        p = np.array([[x, 1600., 125.] for x in (-36., 36.)])
        n = np.tile([0., 0., 1.], (2, 1))
        rgb = np.tile([130., 75., 55.], (2, 1))
        c = orbital_planes.shade(p, n, np.ones(2), 0., rgb, orbital_planes.COMMANDER)
        self.assertGreater(c[:, 0].min(), 134.)
        np.testing.assert_array_equal(orbital_planes.shade(
            p, n, np.zeros(2), 0., rgb, orbital_planes.COMMANDER), rgb)

    def test_shape_uv_neutral_or_outside_brow_is_exactly_unchanged(self):
        p = np.array([[12., 1640., 112.], [12., 1550., 112.]])
        uv = np.array([[150., 170.], [150., 110.]])
        visible = np.ones(2)
        np.testing.assert_array_equal(
            orbital_planes.shape_uv(p, uv, visible, 0., orbital_planes.OrbitalPlanes()), uv)
        shaped = orbital_planes.shape_uv(p, uv, visible, 0., orbital_planes.COMMANDER)
        np.testing.assert_array_equal(shaped[1], uv[1])

    def test_shade_is_lighting_aware_local_and_non_mutating(self):
        p = np.array([
            [32., 1640., 112.], [32., 1617.5, 112.], [36., 1605., 112.],
            [36., 1595., 112.], [55., 1605., 112.], [36., 1500., 112.],
        ])
        normals = np.tile([0., 0., 1.], (len(p), 1))
        rgb = np.array([[178., 112., 78.]] * len(p))
        original = rgb.copy()
        result = orbital_planes.shade(p, normals, np.ones(len(p)), 0., rgb,
                                      orbital_planes.COMMANDER)
        self.assertFalse(np.shares_memory(result, rgb))
        np.testing.assert_array_equal(rgb, original)
        self.assertLess(result[0, 0], rgb[0, 0])
        self.assertGreater(result[1, 0], rgb[1, 0])
        self.assertLess(result[2, 0], rgb[2, 0])
        self.assertLess(result[2, 1], rgb[2, 1])
        self.assertGreater(result[3, 0], rgb[3, 0])
        np.testing.assert_array_equal(result[4:], rgb[4:])
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue(((result >= 0.) & (result <= 255.)).all())

    def test_zero_controls_are_bitwise_identity_and_inputs_are_validated(self):
        p = np.array([[32., 1625., 112.]])
        uv = np.array([[160., 145.]])
        rgb = np.array([[170., 100., 70.]])
        planes = orbital_planes.OrbitalPlanes()
        np.testing.assert_array_equal(orbital_planes.shape_uv(
            p, uv, np.ones(1), 0., planes), uv)
        np.testing.assert_array_equal(orbital_planes.shade(
            p, np.ones((1, 3)), np.ones(1), 0., rgb, planes), rgb)
        with self.assertRaises(ValueError):
            orbital_planes.shape_uv(np.zeros((1, 2)), uv, np.ones(1), 0., planes)
        with self.assertRaises(ValueError):
            orbital_planes.shade(p, np.ones((1, 2)), np.ones(1), 0., rgb, planes)


if __name__ == "__main__":
    unittest.main()
