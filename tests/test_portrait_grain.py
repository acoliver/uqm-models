import unittest
import numpy as np
from human_face import orbit_material as material


class Grain(unittest.TestCase):
    def test_grain_is_repeatable_directional_and_bounded(self):
        from human_face import portrait_grain as pg
        x, y = np.meshgrid(np.arange(6., 18., .1), np.arange(1515., 1530., .1))
        p = np.column_stack((x.ravel(), y.ravel(), x.ravel()*0+145))
        a = pg.whiskers(p)
        np.testing.assert_array_equal(a, pg.whiskers(p[::-1])[::-1])
        self.assertGreater(a.std(), 3.)
        self.assertLess(abs(a.mean()), 2.)
        self.assertLess(abs(a).max(), 38.)
        g = a.reshape(x.shape)
        self.assertGreater(np.diff(g, axis=1).std(), np.diff(g, axis=0).std())

    def test_protected_regions_and_defaults(self):
        from human_face import portrait_grain as pg
        self.assertEqual(material.Portrait(None,None,None,None,None).grain, 0.)
        p = np.array([[0,1554,145], [0,1501,119], [80,1534,37], [32,1625,125], [4,1524,50]],float)
        np.testing.assert_array_equal(pg.whiskers(p), 0.)

    def test_iris_detail_retains_uniform_colors(self):
        from human_face import portrait_grain as pg
        uv = np.array([[93.,146.],[165.,144.]])
        tex = np.ones((2, 3))*51.
        def flat(image, coord):
            return np.full((len(coord),3),51.)
        np.testing.assert_array_equal(pg.edge(tex, uv, flat, None), 0.)

    def test_keep_upper_lip_and_corners_clear(self):
        from human_face import portrait_grain as pg
        p = np.array([[x, y, 147.] for x in range(-28, 29) for y in range(1543, 1567)])
        np.testing.assert_array_equal(pg.whiskers(p), 0.)

    def test_no_synchronized_beard_rows(self):
        from human_face import portrait_grain as pg
        x, y = np.meshgrid(np.arange(-18., 18., .1), np.arange(1515., 1536., .1))
        p = np.column_stack((x.ravel(), y.ravel(), x.ravel()*0+145))
        power = np.abs(pg.whiskers(p))
        phase = (p[:, 1]+.12*p[:, 0])/3.5
        coherence = abs(power @ np.exp(2j*np.pi*phase))/power.sum()
        self.assertLess(coherence, .12)
