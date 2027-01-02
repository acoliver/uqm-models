import unittest

import numpy as np
from opal.skin import skin_render as skin

from keelmove.groom import refine
from opal.ensemble import cape
from opal.sweep.tips import refine as refine_tips


class ShoulderGroomRefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = refine_tips(cape.groom())
        cls.result = refine(cls.source)

    def test_keep_crown_and_rear_guides_in_place(self):
        source, result = self.source['points'], self.result['points']
        np.testing.assert_array_equal(source[:, 0], result[:, 0])
        np.testing.assert_array_equal(self.source['scalp_ids'], self.result['scalp_ids'])
        np.testing.assert_array_equal(result[:, 0], skin.model()['v'][self.source['scalp_ids']])
        covered = ((source[:, 0, 1] > 320) & (source[:, 0, 2] > 100))
        self.assertGreater(int(covered.sum()), 15000)
        self.assertGreaterEqual(int((covered & (result[:, 0, 1] > 320)).sum()), 15000)

    def test_lock_endings_follow_the_wave_and_break_up_the_cut_line(self):
        p = self.result['points']
        x, y, z = p[:, -1].T
        at_shoulder = (x > 540) & (x < 615) & (z > 84) & (y < 70) & ~self.result['orange']
        sweep = p[at_shoulder, -1, 0] - p[at_shoulder, -6, 0]
        self.assertGreater(np.median(abs(sweep)), 6.)
        self.assertGreater(np.std(y[(x < 370) & (x > 310) & (z > 122) &
                                     (y > 108) & (y < 158) & ~self.result['orange']]), 5.)

    def test_dark_tips_follow_the_visible_dressed_shoulder_surface(self):
        from opal.skin import skin_render as skin

        v, f, *_ = cape.dressed()
        surface, _, _ = skin.raster((v - [250, -80, 0]) * [2, 2, 1], f, 960, 700)
        tips = self.result["points"][:, -1]
        dark = ~self.result["orange"]
        x, y, z = tips.T
        px = np.rint((x - 250) * 2).astype(int)
        py = np.rint((y + 80) * 2).astype(int)
        inside = (dark & (x >= 540) & (x <= 610) & (y >= 10) & (y <= 60) &
                  (px >= 0) & (px < surface.shape[1]) &
                  (py >= 0) & (py < surface.shape[0]))
        visible = np.zeros(len(tips), dtype=bool)
        rows = np.flatnonzero(inside)
        valid = surface[py[rows], px[rows]] >= 0
        rows = rows[valid]
        visible[rows] = z[rows] > surface[py[rows], px[rows]] + 2
        self.assertGreaterEqual(int(visible.sum()), 300)

    def test_dark_siblings_support_the_orange_tail_in_front_of_it(self):
        tips = self.result["points"][:, -1]
        dark = ~self.result["orange"]
        x, y, z = tips.T
        along_tail = dark & (x >= 315) & (x <= 370) & (y >= 108) & (y <= 158) & (z > 122)
        self.assertGreaterEqual(int(along_tail.sum()), 100)

    def test_refinement_preserves_every_root_orange_strand_and_source(self):
        source = self.source
        before = source["points"].copy()
        result = self.result
        self.assertIsNot(result, source)
        np.testing.assert_array_equal(source["points"], before)
        np.testing.assert_array_equal(result["points"][:, 0], source["points"][:, 0])
        np.testing.assert_array_equal(result["orange"], source["orange"])
        self.assertEqual(result["points"].shape, (59170, 86, 3))
        np.testing.assert_array_equal(result["points"][source["orange"]],
                                      source["points"][source["orange"]])

    def test_visible_anterior_curtain_includes_the_previously_missed_ends(self):
        source = self.source["points"]
        result = self.result["points"]
        middle = source[:, 55:66]
        anterior = ((np.max(middle[:, :, 0], axis=1) > 530.) &
                    (np.max(middle[:, :, 2], axis=1) > 60.))
        shoulder = source[:, -1, 0] > 500.
        visible = (anterior | shoulder) & ~self.source["orange"]
        old = ((source[:, -1, 0] > 500.) & (source[:, -1, 1] > 36.) &
               ~self.source["orange"])
        self.assertGreater(int(visible.sum() - old.sum()), 8762)
        np.testing.assert_array_equal(result[visible, 0], source[visible, 0])
        self.assertGreater(float(np.median(result[visible, -1, 1] -
                                           source[visible, -1, 1])), 10.)
        self.assertGreater(float(np.ptp(result[visible, -1, 1])), 30.)
        displacement = np.linalg.norm(result[visible, 8:-5] - source[visible, 8:-5], axis=2)
        self.assertGreater(float(np.quantile(displacement, .9)), 3.)

    def test_shoulder_side_has_staggered_curled_lengths_and_tapered_tips(self):
        source = self.source["points"]
        result = self.result["points"]
        side = ((source[:, -1, 0] > 500.) & ~self.source["orange"])
        self.assertGreater(int(side.sum()), 1000)
        source_end = source[side, -1]
        result_end = result[side, -1]
        self.assertGreater(float(np.ptp(result_end[:, 1])), 150.)
        self.assertGreater(float(np.std(result_end[:, 1] - source_end[:, 1])), 5.)
        self.assertGreater(float(np.ptp(result_end[:, 0])), 12.)
        before_tip = np.linalg.norm(np.diff(source[side, -6:], axis=1), axis=2)
        after_tip = np.linalg.norm(np.diff(result[side, -6:], axis=1), axis=2)
        self.assertLess(float(np.median(after_tip[:, -1])),
                        float(np.median(before_tip[:, -1])) * .65)
        displacement = np.linalg.norm(result[side, 8:-5] - source[side, 8:-5], axis=2)
        self.assertGreater(float(np.quantile(displacement, .9)), 3.)
        self.assertLess(float(np.max(np.linalg.norm(result[side, 0] - source[side, 0], axis=1))), 1e-6)

    def test_native_temple_fibers_flow_down_the_shoulder_instead_of_the_shared_ribbon(self):
        from opal.fall import drape

        native = drape.waves()
        mask = ((native["points"][:, -1, 0] > 315.) &
                (native["points"][:, -1, 0] < 425.) & ~native["orange"])
        count = len(native["points"])
        source = self.source["points"][:count][mask]
        result = self.result["points"][:count][mask]
        self.assertEqual(int(mask.sum()), 10047)
        self.assertGreater(float(np.median(result[:, 45, 1] - result[:, -1, 1])), 120.)
        self.assertGreater(float(np.median(np.ptp(result[:, 45:, 0], axis=1))), 18.)
        self.assertGreater(float(np.median(np.linalg.norm(result[:, 45:] - source[:, 45:], axis=2))), 20.)
        np.testing.assert_array_equal(result[:, 0], source[:, 0])

    def test_dark_neighbors_blend_streak_edges_without_moving_orange_lock(self):
        source = self.source["points"]
        result = self.result["points"]
        orange = self.source["orange"]
        orange_roots = np.unique(source[orange, 0], axis=0)
        dark_neighbors = (~orange) & np.any(
            np.all(source[:, None, 0, :] == orange_roots[None, :, :], axis=2), axis=1)
        self.assertGreaterEqual(int(dark_neighbors.sum()), 4)
        np.testing.assert_array_equal(result[orange], source[orange])
        self.assertGreater(float(np.max(np.linalg.norm(
            result[dark_neighbors, 10:, :] - source[dark_neighbors, 10:, :], axis=2))), 1.)
        np.testing.assert_array_equal(result[dark_neighbors, 0], source[dark_neighbors, 0])


if __name__ == "__main__":
    unittest.main()
