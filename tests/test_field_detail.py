import unittest

import numpy as np
from human_face import field_detail


class FieldDetail(unittest.TestCase):
    def test_portrait_defaults_and_whisker_cell_continuity(self):
        from human_face.orbit_material import Portrait
        self.assertEqual(Portrait.weathering, 0.)
        # Evaluate both sides of the model-space cell seams.
        a = np.linspace(0., 45., 2000)
        y = 5.2 * 294 - .16*a
        f = field_detail._stubble
        z = np.full_like(y, 127.)
        self.assertLess(np.max(np.abs(f(a,y-1e-6,z)-f(a,y+1e-6,z))), .001)

    def test_underside_and_corners_do_not_stretch_or_glitter(self):
        x, z = np.meshgrid(np.linspace(-20., 20., 161), np.linspace(95., 130., 141))
        f = field_detail._stubble
        np.testing.assert_array_equal(f(x, np.full_like(x, 1508.), z), 0.)
        x, y = np.meshgrid(np.linspace(22., 43., 160), np.linspace(1544., 1564., 120))
        side = f(x, y, np.full_like(x, 125.))
        self.assertLess(side.max(), .45)
        self.assertLess(side.min(), -.15)

    def test_neutral_and_input_are_unchanged(self):
        p = np.array([[0., 1550., 120.], [35., 1520., 90.]])
        rgb = np.array([[150., 100., 70.], [120., 80., 60.]])
        original = rgb.copy()
        out = field_detail.apply(p, rgb, 27., 0.)
        np.testing.assert_array_equal(out, rgb)
        np.testing.assert_array_equal(rgb, original)
        self.assertIsNot(out, rgb)

    def test_stubble_is_sparse_directional_and_repeatable(self):
        x, y = np.meshgrid(np.arange(-43., 44., .16), np.arange(1508., 1564., .16))
        p = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 111.)))
        rgb = np.full((len(p), 3), [145., 91., 67.])
        delta = field_detail.apply(p, rgb, 0., .8) - rgb
        np.testing.assert_array_equal(delta, field_detail.apply(p, rgb, 0., .8) - rgb)
        self.assertGreater(np.count_nonzero(np.abs(delta[:, 0]) > .05), len(p) * .01)
        self.assertLess(np.count_nonzero(np.abs(delta[:, 0]) > .05), len(p) * .65)
        self.assertLess(np.max(np.abs(delta)), 20.)
        field = delta[:, 0].reshape(x.shape)
        self.assertGreater(np.diff(field, axis=1).std(), np.diff(field, axis=0).std())

    def test_creases_are_local_and_yaw_does_not_move_model_detail(self):
        x, y = np.meshgrid(np.arange(-38., 39., .2), np.arange(1650., 1683., .2))
        p = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 137.)))
        rgb = np.full((len(p), 3), [145., 91., 67.])
        front = field_detail.apply(p, rgb, 0., 1.)
        turned = field_detail.apply(p, rgb, 68., 1.)
        np.testing.assert_array_equal(front, turned)
        self.assertGreater(np.count_nonzero(np.abs(front[:, 0] - rgb[:, 0]) > .02), 0)
        self.assertLess(np.max(np.abs(front - rgb)), 8.)

    def test_protected_anatomy_and_body_are_exact(self):
        p = np.array([
            [0., 1554., 145.], [32., 1625., 125.], [32., 1640., 132.],
            [8., 1578., 130.], [0., 1550., 75.], [85., 1580., 75.],
            [0., 1680., 45.], [0., 1450., 110.], [0., 1550., 170.],
        ])
        rgb = np.tile([130., 82., 61.], (len(p), 1))
        np.testing.assert_array_equal(field_detail.apply(p, rgb, 0., 1.), rgb)

    def test_amount_scales_without_global_shift(self):
        p = np.array([[14., 1531., 110.], [-21., 1543., 104.], [0., 1662., 138.]])
        rgb = np.tile([140., 90., 66.], (len(p), 1))
        half = field_detail.apply(p, rgb, 0., .5) - rgb
        full = field_detail.apply(p, rgb, 0., 1.) - rgb
        np.testing.assert_allclose(half, full * .5, atol=1e-12)
        self.assertGreater(np.max(np.abs(full)), 0.)


if __name__ == "__main__":
    unittest.main()
