import unittest
import numpy as np
from human_face.hair_border import flow
from human_face.pinna import rim_height


class RearTransition(unittest.TestCase):
    def test_vertical_band_carries_the_crown_sweep_into_the_fade(self):
        # Median root depths and displacements at three successive rear sections.
        x = np.linspace(-28., 28., 113)
        for y, z, dy in [(1595., -68., -17.), (1605., -69., -16.), (1615., -69., -13.)]:
            roots = np.column_stack((x, x*0+y, x*0+z))
            points = roots[:, None] + np.linspace(0., 1., 30)[None,:,None]*[0., dy, 0.]
            data = dict(points=points, width=np.full(len(x), .02))
            flow(data, rim_height)
            delta = data['points'] - points
            dx = delta[:, -1, 0]
            self.assertLess(np.median(dx), -1.5)
            self.assertGreater(np.ptp(dx), 3.)
            self.assertLess(np.max(np.abs(np.diff(dx))), .65)
            self.assertLess(np.max(np.abs(delta[:,1])), .02)
            self.assertGreater(np.min(data['width']), .015)

    def test_upper_roll_does_not_inherit_sideburn_thinning(self):
        roots = np.array([[68., 1690., 53.], [-68., 1690., 53.]])
        data = dict(points=np.repeat(roots[:,None], 30, axis=1), width=np.full(2, .1))
        flow(data, rim_height)
        self.assertGreater(data['width'].min(), .083)
