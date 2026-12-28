"""Finite-radius width constraints for fibers near triangle meshes."""

import unittest

import numpy as np

from human_face import strand_mesh


class FiberWidthTests(unittest.TestCase):
    def setUp(self):
        self.vertices = np.array([
            [-2., -2., 0.], [2., -2., 0.], [0., 2., 0.],
        ])
        self.faces = np.array([[0, 1, 2]], dtype=np.int64)
        self.ids = np.array([0])
        self.bc = np.array([[.25, .25, .5]])

    @staticmethod
    def strands(z):
        points = np.zeros((len(z), 30, 3), dtype=np.float32)
        points[:, 0] = [0., -1.0 / 3.0, 0.]
        points[:, 1:, 2] = np.asarray(z)[:, None]
        return points

    def test_caps_only_widths_with_finite_radius_penetration(self):
        points = self.strands([.01, .20])
        original = points.copy()
        widths = np.array([.2, .2], dtype=np.float32)
        constrained = strand_mesh.constrain_fiber_widths(
            points, widths, self.vertices, self.faces)
        t = np.linspace(0., 1., 30)[1:]
        smooth_a = np.clip(t * 3.6, 0., 1.)
        smooth_a = smooth_a * smooth_a * (3. - 2. * smooth_a)
        smooth_b = np.clip((t - .54) / .49, 0., 1.)
        smooth_b = smooth_b * smooth_b * (3. - 2. * smooth_b)
        taper = (.10 + .90 * smooth_a) * (1. - .91 * smooth_b)
        self.assertLess(constrained[0], widths[0])
        self.assertAlmostEqual(float(constrained[0]), .98 * .01 / taper.max(), places=6)
        self.assertEqual(float(constrained[1]), float(widths[1]))
        np.testing.assert_array_equal(points, original)

    def test_uses_renderer_taper_and_all_post_root_samples(self):
        points = self.strands([.2])
        points[0, 29, 2] = .005
        width = np.array([.2], dtype=np.float32)
        constrained = strand_mesh.constrain_fiber_widths(
            points, width, self.vertices, self.faces)
        t = 1.0
        fade = min(1., max(0., (t - .54) / .49))
        fade = fade * fade * (3. - 2. * fade)
        taper = (0.10 + 0.90) * (1. - .91 * fade)
        self.assertAlmostEqual(float(constrained[0]), .98 * .005 / taper, places=5)

    def test_does_not_expand_width_or_move_roots(self):
        points = self.strands([.2])
        root = points[:, 0].copy()
        widths = np.array([.01], dtype=np.float32)
        constrained = strand_mesh.constrain_fiber_widths(
            points, widths, self.vertices, self.faces)
        np.testing.assert_array_equal(constrained, widths)
        np.testing.assert_array_equal(points[:, 0], root)

    def test_width_validation(self):
        points = self.strands([.1])
        for widths in (np.array([-1.]), np.array([np.nan]), np.array([.1, .2])):
            with self.subTest(widths=widths), self.assertRaises(ValueError):
                strand_mesh.constrain_fiber_widths(points, widths, self.vertices, self.faces)


if __name__ == "__main__":
    unittest.main()
