import unittest
import numpy as np

from human_face import orbit_material as om


class MentalisTest(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[x, 1523., 152.] for x in (-26, -8, -2, 0, 2, 8, 26)])
        self.n = np.tile([0., 0., 1.], (len(self.p), 1))

    def test_paired_surface_and_taper(self):
        from human_face import mentalis as m
        h = m.height(self.p, m.COMMANDER)
        np.testing.assert_allclose(h, h[::-1])
        self.assertLess(h[3], 0.)
        self.assertGreater(h[5], .25)
        self.assertLess(h[6], 0.)
        self.assertGreater(h[5]-h[3], .75)
        np.testing.assert_array_equal(m.height(self.p, m.Form()), np.zeros(len(h)))

    def test_rotates_gradient_with_the_head(self):
        from human_face import mentalis as m
        for yaw in (0, 32, -32, 90, -90):
            s, c = np.sin(np.radians(yaw)), np.cos(np.radians(yaw))
            r = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
            n, shade = m.relief(self.p, self.n @ r, yaw, m.COMMANDER)
            local = n @ r.T
            self.assertLess(local[4, 0], -.06)
            self.assertGreater(local[2, 0], .06)
            self.assertLess(shade[3], shade[5])
            np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.)
            self.assertTrue(np.all(local[:, 2] > .85))
        np.testing.assert_array_equal(self.n[:, 2], 1.)

    def test_locked_lip_neck_jaw_and_back(self):
        from human_face import mentalis as m
        p = np.array([[0, 1543, 145], [0, 1498, 130], [43, 1527, 135],
                      [0, 1522, 87], [9, 1554, 150], [30, 1625, 120]], float)
        n = self.n[:len(p)].astype('f')
        new, shade = m.relief(p, n, 0., m.COMMANDER)
        np.testing.assert_array_equal(n, new, strict=True)
        np.testing.assert_array_equal(shade, 1.)
        np.testing.assert_array_equal(m.height(p, m.COMMANDER), 0.)

    def test_neutral_and_opt_in_material(self):
        def zeros(p):
            return (np.zeros(len(p)),)*5
        material = om.Portrait(zeros, None, None, None, None)
        from dataclasses import replace
        from human_face import mentalis as m
        self.assertEqual(material.chin, m.Form())
        a = material.surface(self.p, self.n, np.ones(len(self.p)))
        b = replace(material, chin=m.COMMANDER).surface(self.p, self.n, np.ones(len(self.p)))
        self.assertGreater(b[[1, 5]].mean()-b[3].mean(), 8.)
        self.assertTrue(np.all(np.isfinite(a)))
