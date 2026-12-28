import unittest
import numpy as np
from human_face import daylight as sun
from human_face.orbit_material import Portrait


class Daylight(unittest.TestCase):
    def apply(self, points, controls, yaw=0, visibility=1., rgb=(155., 94., 72.)):
        p = np.asarray(points, float)
        return sun.apply(p, np.tile([0., 0., 1.], (len(p), 1)), yaw,
                         np.full(len(p), visibility), np.tile(rgb, (len(p), 1)), controls)

    def test_selective_red_excess_and_falloff(self):
        p = [[32., y, 124.] for y in (1625, 1619, 1615, 1612, 1604)]
        d = self.apply(p, sun.Light(rim=1.)) - [155., 94., 72.]
        np.testing.assert_array_equal(d[[0, 3, 4]], 0.)
        self.assertLess(d[1, 0]-d[1, 1:].mean(), -12.)
        self.assertLess(abs(d[1] @ [.21, .72, .07]), 5.)
        self.assertGreater(d[2, 0], d[1, 0])

    def test_preserve_unseen_and_default(self):
        p = [[-32., 1619., 124.], [32., 1626., 123.], [44., 1598., 110.]]
        self.assertEqual(Portrait.daylight, sun.Light())
        for light, yaw, vis in [(sun.Light(), 0, 1.), (sun.COMMANDER, 0, 0.),
                                (sun.COMMANDER, 90, 1.)]:
            np.testing.assert_array_equal(self.apply(p, light, yaw, vis), [[155., 94., 72.]]*3)
        with self.assertRaises(ValueError):
            sun.Light(fill=float('nan'))

    def test_soft_key_and_gaze_are_separate(self):
        p = [[33., 1613., 119.], [32., 1625., 120.], [0., 1554., 150.],
             [75., 1600., 30.], [35., 1615., 10.], [30., 1470., 60.]]
        key = self.apply(p, sun.Light(fill=1.), rgb=(90., 52., 40.)) - [90., 52., 40.]
        self.assertGreater(key[0, 1], 6.)
        np.testing.assert_array_equal(key[1:], 0.)
        iris = self.apply(p, sun.Light(gaze=1.), rgb=(76., 73., 72.)) - [76., 73., 72.]
        self.assertGreater(iris[1, 2], iris[1, 0]+4.)
        np.testing.assert_array_equal(iris[[0, 2, 3, 4, 5]], 0.)

    def test_key_lifts_lower_rim_without_reintroducing_flush(self):
        p = [[x, 1619., 124.] for x in (-32., 32.)]
        d = self.apply(p, sun.COMMANDER) - [155., 94., 72.]
        self.assertTrue(np.all(d[:, 0]-d[:, 1] < -9.))
        self.assertTrue(np.all(d @ [.21, .72, .07] > 3.))
        self.assertGreater(d[1, 1], d[0, 1])
