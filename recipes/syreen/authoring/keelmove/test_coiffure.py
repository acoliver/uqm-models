import unittest

import numpy as np

from opal.ensemble import cape
from opal.skin import skin_render as skin
from opal.sweep.tips import refine as refine_tips
from keelmove.groom import refine as refine_groom
from keelmove.coiffure import shape


class RootFittedCoiffureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = refine_groom(refine_tips(cape.groom()))
        cls.result = shape(cls.source)

    def test_preserves_registered_roots_orange_identities_and_source(self):
        source, result = self.source, self.result
        self.assertIsNot(source, result)
        self.assertIsNot(source['points'], result['points'])
        np.testing.assert_array_equal(source['points'][:, 0],
                                      skin.model()['v'][source['scalp_ids']])
        np.testing.assert_array_equal(result['points'][:, 0], source['points'][:, 0])
        np.testing.assert_array_equal(result['scalp_ids'], source['scalp_ids'])
        np.testing.assert_array_equal(result['orange'], source['orange'])
        self.assertEqual(len(result['points']), 59170)
        self.assertEqual(int(result['orange'].sum()), 690)
        self.assertGreater(float(np.max(np.abs(source['points'] - result['points']))), 1.)

    def test_smooth_crown_and_temple_are_narrower_without_lifting_off_scalp(self):
        before, after = self.source['points'], self.result['points']
        roots = before[:, 0]
        crown = (~self.source['orange'] & (roots[:, 1] > 320) & (roots[:, 2] > 115))
        sample = slice(12, 48)
        old_radius = np.abs(before[crown][:, sample, 0] - 478.)
        new_radius = np.abs(after[crown][:, sample, 0] - 478.)
        self.assertLess(float(np.quantile(new_radius, .95)),
                        float(np.quantile(old_radius, .95)) * .88)
        np.testing.assert_array_equal(after[crown, 0], before[crown, 0])
        self.assertLess(float(np.max(np.linalg.norm(after[crown, 1] -
                                                    before[crown, 1], axis=1))), 4.)

    def test_temple_locks_flow_down_and_back_over_the_dressed_shoulder(self):
        before, after = self.source['points'], self.result['points']
        roots = before[:, 0]
        temple = (~self.source['orange'] & (roots[:, 1] > 280) &
                  (roots[:, 2] > 70) & (roots[:, 2] < 180))
        displacement = after[temple, -1, 1] - before[temple, -1, 1]
        self.assertLess(float(np.median(displacement)), -60.)
        path = after[temple, 44:]
        self.assertGreater(float(np.median(np.ptp(path[:, :, 0], axis=1))), 45.)
        step = np.linalg.norm(np.diff(path, axis=1), axis=2)
        self.assertLess(float(np.quantile(step, .99)), 48.)
        self.assertGreater(float(np.quantile(after[temple, -1, 1], .75)), 15.)

    def test_copper_strand_is_thinner_tapered_and_not_blunt_at_root(self):
        before, after = self.source['points'], self.result['points']
        orange = self.source['orange']
        self.assertEqual(int(orange.sum()), 690)
        before_spread = np.quantile(np.linalg.norm(before[orange, 4] -
                                                    before[orange, 4].mean(axis=0), axis=1), .9)
        after_spread = np.quantile(np.linalg.norm(after[orange, 4] -
                                                   after[orange, 4].mean(axis=0), axis=1), .9)
        self.assertLess(float(after_spread), float(before_spread) * .9)
        np.testing.assert_array_equal(after[orange, 0], before[orange, 0])
        late = np.linalg.norm(np.diff(after[orange, -8:], axis=1), axis=2)
        self.assertLess(float(np.median(late[:, -1])),
                        float(np.median(late[:, 0])) * 1.15)

    def test_front_and_quarter_projection_keep_fibers_out_of_face_region(self):
        from opal.ensemble import view

        camera = view.camera(0.)
        head = skin.model()['v'][skin.still.head()['ids']]
        for yaw in (0., 35.):
            camera = view.camera(yaw)
            face = head @ camera[:3] + camera[3]
            # Compare new fibers with the already-approved groom in the same
            # projection: shaping must not add coverage over the face.
            face_box = (np.quantile(face[:, 0], .06), np.quantile(face[:, 0], .94),
                        np.quantile(face[:, 1], .04), np.quantile(face[:, 1], .60))
            counts = []
            for fibers in (self.source['points'], self.result['points']):
                projected = fibers[:, 20:72:4].reshape(-1, 3) @ camera[:3] + camera[3]
                inside = ((projected[:, 0] > face_box[0] + 18) &
                          (projected[:, 0] < face_box[1] - 18) &
                          (projected[:, 1] > face_box[2] + 22) &
                          (projected[:, 1] < face_box[3] - 8))
                counts.append(int(inside.sum()))
                self.assertTrue(np.isfinite(projected).all())
            self.assertLessEqual(counts[1], counts[0])


if __name__ == '__main__':
    unittest.main()
