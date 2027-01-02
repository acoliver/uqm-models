import unittest

import numpy as np

from keelmove.groom import refine
from opal.ensemble import cape
from opal.sweep.tips import refine as refine_tips


class HairlineFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = refine_tips(cape.groom())
        cls.result = refine(cls.source)
        cls.before = cls.source["points"]
        cls.after = cls.result["points"]
        cls.dark = ~cls.source["orange"]

    def test_part_and_forehead_transition_have_varied_short_flyaways(self):
        roots = self.before[:, 0]
        hairline = (self.dark & (roots[:, 1] > 348.) &
                    (roots[:, 2] > 70.) & (roots[:, 2] < 155.))
        self.assertGreater(int(hairline.sum()), 3500)
        motion = np.linalg.norm(self.after[hairline, 8:40] -
                                self.before[hairline, 8:40], axis=2)
        self.assertGreater(int((np.max(motion, axis=1) > 2.5).sum()), 900)
        self.assertGreater(float(np.median(np.max(motion, axis=1))), 6.5)
        self.assertGreater(float(np.std(np.max(motion, axis=1))), 2.0)
        np.testing.assert_array_equal(self.after[hairline, 0], self.before[hairline, 0])

    def test_outer_crown_is_lowered_without_moving_registered_roots(self):
        roots = self.before[:, 0]
        crown = (self.dark & (roots[:, 1] > 320.) & (roots[:, 2] > 115.) &
                 (roots[:, 0] > 455.) & (roots[:, 0] < 510.))
        self.assertGreater(int(crown.sum()), 5000)
        vertical = np.median(self.after[crown, 48:70, 1] -
                             self.before[crown, 48:70, 1], axis=1)
        self.assertLess(float(np.median(vertical)), -8.)
        self.assertGreaterEqual(int(crown.sum()), 5000)
        np.testing.assert_array_equal(self.after[crown, 0], self.before[crown, 0])

    def test_rear_sheet_flows_down_and_back_in_target_spatial_band(self):
        source = self.before
        roots = source[:, 0]
        band = ((source[:, 42:80, 0] > 280.) & (source[:, 42:80, 0] < 405.) &
                (source[:, 42:80, 1] > 170.) & (source[:, 42:80, 2] < 105.)).any(axis=1)
        rear = self.dark & band & (roots[:, 1] > 170.)
        self.assertGreater(int(rear.sum()), 500)
        down = np.median(self.after[rear, 52:76, 1] - source[rear, 52:76, 1])
        back = np.median(self.after[rear, 52:76, 2] - source[rear, 52:76, 2])
        self.assertLess(float(down), -8.)
        self.assertLess(float(back), -10.)
        np.testing.assert_array_equal(self.after[rear, 0], source[rear, 0])


    def test_existing_shoulder_tips_and_orange_lock_remain_registered(self):
        orange = self.source["orange"]
        np.testing.assert_array_equal(self.after[orange], self.before[orange])
        np.testing.assert_array_equal(self.after[:, 0], self.before[:, 0])
        side = self.dark & (self.before[:, -1, 0] > 500.)
        self.assertGreater(int(side.sum()), 1000)
        self.assertGreater(float(np.ptp(self.after[side, -1, 1])), 150.)

    def test_dark_temple_tails_stay_smooth_after_orange_lock_nesting(self):
        roots = self.before[:, 0]
        orange_roots = self.source["scalp_ids"][self.source["orange"]]
        siblings = (self.dark & np.isin(self.source["scalp_ids"], orange_roots) &
                    (self.before[:, 40, 0] < 414.) & (self.before[:, 60, 0] > 350.))
        self.assertGreater(int(siblings.sum()), 100)
        curvature = np.linalg.norm(np.diff(self.after[siblings, 32:], n=2, axis=1), axis=2)
        baseline = np.linalg.norm(np.diff(self.before[siblings, 32:], n=2, axis=1), axis=2)
        self.assertLess(float(np.percentile(curvature, 99.5)),
                        float(np.percentile(baseline, 99.5)) + 8.)
        self.assertLess(float(np.max(curvature)), 72.)
        np.testing.assert_array_equal(self.after[siblings, 0], roots[siblings])

    def test_draped_shoulder_locks_do_not_get_scalp_flow_added_to_them(self):
        roots = self.before[:, 0]
        draped = (self.dark & (roots[:, 1] > 170.) & (roots[:, 0] > 535.) &
                  (self.before[:, 60, 0] > 535.) & (self.before[:, -1, 0] > 500.))
        self.assertGreater(int(draped.sum()), 100)
        bend = np.diff(self.after[draped, 54:], n=2, axis=1)
        self.assertLess(float(np.percentile(np.linalg.norm(bend, axis=2), 99.)), 48.)
        np.testing.assert_array_equal(self.after[draped, 0], roots[draped])


    def test_long_rear_flow_moves_below_shoulder_without_moving_roots(self):
        source = self.before
        roots = source[:, 0]
        rear = (self.dark & (roots[:, 0] > 400.) & (roots[:, 0] < 500.) &
                (roots[:, 1] > 300.) & (source[:, 65, 0] < 220.) &
                (source[:, 65, 1] > 70.))
        self.assertGreater(int(rear.sum()), 500)
        drop = np.median(self.after[rear, 48:72, 1] - source[rear, 48:72, 1])
        self.assertLess(float(drop), -100.)
        np.testing.assert_array_equal(self.after[rear, 0], roots[rear])

    def test_temple_curls_keep_varied_terminal_heights_and_join_at_sample_45(self):
        from opal.fall import drape

        native = drape.waves()
        mask = ((native["points"][:, -1, 0] > 315.) &
                (native["points"][:, -1, 0] < 425.) & ~native["orange"])
        points = self.after[:len(mask)][mask]
        self.assertGreater(float(np.std(points[:, -1, 1])), 18.)
        incoming = points[:, 45] - points[:, 44]
        outgoing = points[:, 46] - points[:, 45]
        alignment = np.sum(incoming * outgoing, axis=1) / np.maximum(
            np.linalg.norm(incoming, axis=1) * np.linalg.norm(outgoing, axis=1), 1e-8)
        self.assertGreater(float(np.median(alignment)), .75)

if __name__ == "__main__":
    unittest.main()
