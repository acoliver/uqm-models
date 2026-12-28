"""Separate the rim light response from the local fold normals."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from human_face import orbit_material, pinna


class EarLight(unittest.TestCase):
    def test_grazing_edge_tracks_ear_chart_without_dimming_skin(self):
        # Move only the cartilage chart away for a control with identical skin.
        points = np.array([[-78.,1606.,18.], [-78.,1606.,18.], [-78.,1430.,18.],
                           [-53.,1606.,90.], [-78.,1606.,72.], [-78.,1606.,4.]])
        normals = np.tile([-1., 0., 0.], (len(points), 1))
        normals[1] = [0., 0., 1.]
        def detail(p):
            return (np.zeros(len(p)),) * 5
        shader = orbit_material.Portrait(detail, None, None, None, None, pinna.DEFAULT)
        control = replace(shader, ear=replace(pinna.DEFAULT, center_y=1900.))
        with patch.object(pinna, 'shade', side_effect=lambda p, n, c, **kw: c):
            rgb, old = [s.surface(points, normals, np.ones(len(points)), 90.) for s in (shader, control)]
        np.testing.assert_array_equal(rgb[1:5], old[1:5])
        self.assertTrue(np.all(rgb[[0, 5], 0] < old[[0, 5], 0] - 20.))
        self.assertTrue(np.all(rgb[[0, 5], 0] > 100.))
