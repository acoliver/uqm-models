import sys
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "human_face"))
import pinna


class EarAnatomyControlTests(unittest.TestCase):
    def test_superior_helix_recedes_on_actual_bilateral_rim_vertices(self):
        landmarks = pinna.DEFAULT
        points = np.array([
            [78.04, 1618.83, 11.03], [-78.04, 1618.83, 11.03],
            [79.02, 1620.65, 7.67], [-79.02, 1620.65, 7.67],
            [80.04, 1606., 18.], [-80.04, 1606., 18.],
            [83., 1580., 18.], [72., 1606., 18.],
        ])
        _, baseline = pinna.field(points, replace(landmarks, superior_helix_recline=0.0))
        _, adjusted = pinna.field(points, landmarks)
        retreat = baseline[:, 2] - adjusted[:, 2]
        self.assertTrue(np.all((retreat[:4] >= 3.0) & (retreat[:4] <= 5.0)), retreat)
        np.testing.assert_allclose(retreat[:4], retreat[[0, 0, 2, 2]], atol=.15)
        self.assertLess(abs(retreat[4]), .25)
        self.assertLess(abs(retreat[5]), .25)
        self.assertLess(abs(retreat[6]), .25)
        self.assertLess(abs(retreat[7]), .25)
        self.assertTrue(np.all(adjusted[:4, 2] < -2.8))

    def test_apex_is_inside_support_and_attachment_stays_above_free_tip(self):
        # The uppermost vertices extend beyond the inner cartilage chart.
        samples = np.array([[80.59,1636.35,17.31],[79.22,1636.02,21.19],
                            [82.44,1635.26,12.04],[75.92,1576.33,27.41],
                            [67.67,1576.27,33.52]])
        for side in (1, -1):
            _, delta = pinna.field(samples * [side, 1, 1])
            self.assertTrue(np.all(delta[:3, 2] < -2.0), delta)
            self.assertGreater(delta[4, 1] - delta[3, 1], 5.)
            self.assertGreater(delta[3, 1], -4.6)

    def test_open_tail_and_bifurcation(self):
        u = np.array([-.94, -.90, -.82, .0, .0, .0, .87])
        w = np.array([-.04, .24, .44, -.34, .0, .27, .0])
        h = pinna._cartilage_height(u, w, pinna.DEFAULT)
        self.assertLess(h[:3].max(), 1.25)
        self.assertGreater(h[3], max(h[4], h[5]) + .5)
        self.assertGreater(h[6], 1.2)
        rounded = replace(pinna.DEFAULT, helix_top_rounding=.45)
        other = pinna._cartilage_height(u, w, rounded)
        self.assertGreater(abs(h[6] - other[6]), .15)
        np.testing.assert_allclose(h[:3], other[:3])

    def test_independent_attachment_and_tip_controls(self):
        points = np.array([[67.7,1576.,33.5], [76.,1576.,27.4]])
        base = pinna.DEFAULT
        _, delta = pinna.field(points, base)
        _, raised = pinna.field(points, replace(base, lobe_attachment_rise=5.))
        _, lowered = pinna.field(points, replace(base, lobe_tip_drop=5.2))
        self.assertGreater(raised[0, 1], delta[0, 1] + .4)
        self.assertLess(lowered[1, 1], delta[1, 1] - .8)
        self.assertEqual(raised[1, 1], delta[1, 1])
        self.assertEqual(lowered[0, 1], delta[0, 1])


class PinnaTests(unittest.TestCase):
    def test_default_landmarks_are_immutable_and_expose_pose_controls(self):
        landmarks = pinna.DEFAULT
        self.assertIsInstance(landmarks, pinna.EarLandmarks)
        with self.assertRaises(FrozenInstanceError):
            landmarks.center_y = 1600
        self.assertEqual(landmarks.outer_helix_inset, (2.5, 3.0))
        self.assertAlmostEqual(landmarks.center_y, 1606)
        self.assertGreater(landmarks.height_scale, 0)
        self.assertNotEqual(landmarks.tilt_degrees, 0)
        self.assertNotEqual(landmarks.helix_roll, 0)

    def test_field_is_bilateral_local_and_returns_mask_and_delta(self):
        points = np.array([
            [72, 1606, 18], [-72, 1606, 18], [72, 1580, 18],
            [0, 1606, 18], [110, 1606, 18], [72, 1606, 90],
        ], dtype=float)
        mask, delta = pinna.field(points)
        self.assertEqual(mask.dtype, bool)
        self.assertEqual(mask.tolist(), [True, True, True, False, False, False])
        self.assertEqual(delta.shape, points.shape)
        self.assertAlmostEqual(delta[0, 0], -delta[1, 0])
        np.testing.assert_allclose(delta[0, 1:], delta[1, 1:])
        self.assertTrue(np.all(delta[~mask] == 0))
        self.assertTrue(np.isfinite(delta).all())

    def test_landmark_translation_scale_and_orientation_change_field_and_rim(self):
        points = np.array([[77, 1604, 20], [77, 1620, 29]], dtype=float)
        base = pinna.field(points)[1]
        moved = replace(pinna.DEFAULT, center_y=pinna.DEFAULT.center_y + 8,
                        center_z=pinna.DEFAULT.center_z - 3, height_scale=1.4,
                        tilt_degrees=-12, helix_roll=-0.25)
        changed = pinna.field(points, moved)[1]
        self.assertFalse(np.allclose(base, changed))
        z = np.array([0., 20., 40.])
        self.assertTrue(np.isfinite(pinna.rim_height(z)).all())
        base_rim = pinna.rim_height(z)
        moved_rim = pinna.rim_height(z, moved)
        self.assertFalse(np.allclose(base_rim, moved_rim))
        scaled = replace(pinna.DEFAULT, height_scale=1.4)
        scaled_rim = pinna.rim_height(z, scaled)
        self.assertAlmostEqual(scaled_rim[1] - scaled.center_y,
                               1.4 * (base_rim[1] - pinna.DEFAULT.center_y))

    def test_lobe_is_free_and_lower_than_its_inset_attachment(self):
        y = np.linspace(1572, 1600, 57)
        lateral = np.linspace(62, 91, 59)
        yy, xx = np.meshgrid(y, lateral, indexing="ij")
        points = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, 18.)))
        mask, delta = pinna.field(points)
        x_out = points[:, 0] + delta[:, 0]
        active = mask & (points[:, 1] < 1598)
        self.assertTrue(np.any(active & (np.abs(delta[:, 0]) > 0.5)))
        low_tip = active & (points[:, 1] < 1583)
        root = active & (points[:, 1] > 1590) & (points[:, 1] < 1598)
        self.assertTrue(np.any(low_tip & (x_out > 78)))
        self.assertGreater(np.max(x_out[low_tip]), np.median(x_out[root]) + 3)
        self.assertLessEqual(np.min(points[low_tip, 1]), 1576)
        landmarks = np.array([[77., 1582., 18.], [77., 1596., 27.]])
        _, landmarks_delta = pinna.field(landmarks)
        self.assertGreater(landmarks_delta[0, 0], 0.5)
        self.assertLess(landmarks_delta[1, 0], -0.25)

    def test_rim_and_lobule_recline_without_reducing_lobe_drop(self):
        landmarks = pinna.DEFAULT
        rim = np.array([[78., landmarks.center_y, landmarks.center_z + 16.]])
        _, rim_delta = pinna.field(rim, landmarks)
        self.assertLess(rim_delta[0, 0], -0.4)
        self.assertGreater(rim_delta[0, 0], -0.9)

        lobe = np.array([[83., 1580., 18.], [83., 1594., 26.]])
        _, lobe_delta = pinna.field(lobe, landmarks)
        self.assertLess(lobe_delta[0, 0], 0.8)
        self.assertGreater(lobe_delta[0, 0], 0.3)
        self.assertLess(lobe_delta[0, 1], 0.0)
        self.assertGreater(lobe_delta[1, 1], lobe_delta[0, 1] + 1.0)

    def test_outer_helix_set_is_bilateral_parameterized_and_local(self):
        points = np.array([[87., 1606., 34.], [-87., 1606., 34.],
                           [87., 1580., 18.], [87., 1606., 18.]])
        _, delta = pinna.field(points)
        self.assertLess(delta[0, 0], -1.0)
        self.assertGreater(delta[1, 0], 1.0)
        self.assertNotAlmostEqual(abs(delta[0, 0]), abs(delta[1, 0]), places=2)
        adjusted = replace(pinna.DEFAULT, outer_helix_inset=(1.0, 1.0))
        _, adjusted_delta = pinna.field(points, adjusted)
        self.assertAlmostEqual(delta[2, 0], adjusted_delta[2, 0], places=12)
        self.assertGreater(abs(delta[0, 0]), abs(adjusted_delta[0, 0]))

    def test_plate_retraction_is_parameterized_and_spares_attachments(self):
        points = np.array([[78., 1612., 18.], [78., 1606., 18.],
                           [83., 1580., 18.], [64., 1612., 18.]])
        _, baseline = pinna.field(points)
        reduced = replace(pinna.DEFAULT, plate_retraction=0.0)
        _, unretracted = pinna.field(points, reduced)
        self.assertAlmostEqual(baseline[0, 0] - unretracted[0, 0], -2.0, delta=0.5)
        self.assertAlmostEqual(baseline[1, 0] - unretracted[1, 0], -2.0, delta=0.5)
        self.assertAlmostEqual(baseline[2, 0], unretracted[2, 0], delta=0.25)
        self.assertAlmostEqual(baseline[3, 0], unretracted[3, 0], delta=0.25)

    def test_projecting_posterior_helix_is_retracted_gradually_into_plate(self):
        points = np.array([
            [87.9, 1617., 3.4], [-87.9, 1617., 3.4],
            [86., 1630., 7.5], [-86., 1630., 7.5],
            [83., 1610., 12.], [78., 1610., 12.],
            [83., 1580., 18.], [64., 1612., 18.],
        ])
        _, retracted = pinna.field(points)
        _, baseline = pinna.field(points, replace(pinna.DEFAULT, posterior_retraction=0.0))
        amount = np.abs(retracted[:, 0] - baseline[:, 0])
        self.assertTrue(np.all((amount[:4] >= 2.0) & (amount[:4] <= 3.0)))
        np.testing.assert_allclose(amount[:4], amount[[0, 0, 2, 2]], atol=1e-10)
        self.assertGreater(amount[4], amount[5])
        self.assertLess(amount[5], amount[2])
        self.assertLess(amount[6], 0.25)
        self.assertLess(amount[7], 0.25)

    def test_posterior_retraction_fades_at_the_cartilage_boundary(self):
        p = np.array([[90.9, 1612., 8.], [86., 1636.9, 12.], [86., 1612., -3.9]])
        delta = pinna.field(p)[1] - pinna.field(p, replace(pinna.DEFAULT, posterior_retraction=0.))[1]
        self.assertLess(np.max(np.abs(delta)), .01)

    def test_plate_and_rim_retraction_share_one_displacement_budget(self):
        p = np.array([[83., 1610., 12.], [81., 1606., 18.]])
        flat = replace(pinna.DEFAULT, posterior_retraction=0., plate_retraction=0.)
        dx = pinna.field(p, flat)[1][:, 0] - pinna.field(p)[1][:, 0]
        self.assertTrue(np.all((dx > 1.5) & (dx <= 3.)), dx)

    def test_helix_inset_gate_fades_at_all_local_region_boundaries(self):
        landmarks = pinna.DEFAULT
        points = np.array([
            [landmarks.outer_x - 0.1, 1606., 34.],
            [87., 1575.1, 34.], [87., 1636.9, 34.],
            [87., 1606., -3.9], [87., 1606., 39.9],
        ])
        _, delta = pinna.field(points, landmarks)
        no_inset = replace(landmarks, outer_helix_inset=(0.0, 0.0))
        _, baseline = pinna.field(points, no_inset)
        self.assertTrue(np.all(np.abs(delta[:, 0] - baseline[:, 0]) < 0.2))

    def test_fold_highlight_is_moderated_without_changing_relief_depth(self):
        points = np.array([[72., 1610., 18.], [72., 1600., 22.]])
        normals = np.ones_like(points)
        rgb = np.full((2, 3), 120.)
        shaded = pinna.shade(points, normals, rgb)
        self.assertLess(np.max(shaded - rgb), 48.)
        _, delta = pinna.field(points)
        self.assertTrue(np.any(np.abs(delta[:, 0]) > 0.1))

    def test_lobe_lower_gate_tracks_lateral_center_z(self):
        landmarks = replace(pinna.DEFAULT, center_z=30.)
        points = np.array([[83., 1580., 18.], [83., 1580., 38.]])
        _, delta = pinna.field(points, landmarks)
        self.assertGreater(delta[0, 1], delta[1, 1])

    def test_fold_shading_changes_front_cartilage_but_not_backside_or_unrelated_points(self):
        p = np.array([[72., 1610., 18.], [72., 1600., 22.],
                      [-72., 1610., 18.], [72., 1610., 18.]])
        n = np.array([[1., 0., 0.], [1., 0., 0.], [1., 0., 0.],
                      [-1., 0., 0.]])
        p[3] = [72., 1500., 18.]
        rgb = np.full((4, 3), 120.)
        out = pinna.shade(p, n, rgb)
        self.assertEqual(out.shape, rgb.shape)
        self.assertTrue(np.isfinite(out).all())
        self.assertFalse(np.allclose(out[0], rgb[0]))
        self.assertFalse(np.allclose(out[1], rgb[1]))
        np.testing.assert_array_equal(out[2], rgb[2])
        np.testing.assert_array_equal(out[3], rgb[3])

    def test_directional_fold_shading_uses_signed_yarrow_range_with_soft_shoulder(self):
        y, z = np.meshgrid(np.linspace(1588., 1626., 55),
                           np.linspace(1., 36., 53), indexing="ij")
        points = np.column_stack((np.full(y.size, 72.), y.ravel(), z.ravel()))
        normals = np.tile([1., 0., 0.], (len(points), 1))
        rgb = np.full_like(points, 120.)
        change = pinna.shade(points, normals, rgb)[:, 0] - 120.
        self.assertLess(change.min(), -25.)
        self.assertGreater(change.max(), 25.)
        self.assertLess(change.max(), 90.)
        self.assertGreater(change.max() - change.min(), 65.)

    def test_field_rejects_non_vertex_arrays(self):
        with self.assertRaises(ValueError):
            pinna.field(np.zeros((3, 2)))
        with self.assertRaises(ValueError):
            pinna.field(np.zeros(3))


if __name__ == "__main__":
    unittest.main()
