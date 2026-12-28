import unittest
from dataclasses import replace

import numpy as np

from human_face import pinna


class LobuleTests(unittest.TestCase):
    def test_front_bridge_rises_and_recedes_without_dragging_free_edge(self):
        # Lateral tip, anterior bridge, insertion, upper rim, cheek.
        section = np.array([[75.92, 1576.33, 27.41], [72.66, 1577.01, 34.7],
                            [67.67, 1576.27, 33.52], [80.59, 1636.35, 17.31],
                            [57., 1576., 34.]])
        for sign in (-1, 1):
            p = section * [sign, 1, 1]
            _, baseline = pinna.field(p, replace(pinna.DEFAULT, lobule_recess=0.))
            _, changed = pinna.field(p)
            shift = changed - baseline
            self.assertGreater(shift[1, 1], 1.)
            self.assertLess(shift[1, 0] * sign, -.6)
            self.assertGreater(shift[2, 1], .4)
            np.testing.assert_allclose(shift[[0, 3, 4]], 0., atol=.025)

    def test_smooth_local_support_tracks_anchor(self):
        y = np.linspace(1550., 1606., 561)
        points = np.column_stack((np.full_like(y, 71.), y, np.full_like(y, 35.)))
        def effect(p, ear):
            return pinna.field(p, ear)[1] - pinna.field(p, replace(ear, lobule_recess=0.))[1]
        change = effect(points, pinna.DEFAULT)
        self.assertLess(np.abs(np.diff(change, axis=0)).max(), .08)
        np.testing.assert_allclose(change[[0, -1]], 0.)
        np.testing.assert_allclose(change, effect(points + [0., 10., 6.],
            replace(pinna.DEFAULT, center_y=1616., center_z=24.)), atol=1e-12)
