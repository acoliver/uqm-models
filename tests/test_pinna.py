import sys
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "human_face"))
import pinna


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

    def test_field_rejects_non_vertex_arrays(self):
        with self.assertRaises(ValueError):
            pinna.field(np.zeros((3, 2)))
        with self.assertRaises(ValueError):
            pinna.field(np.zeros(3))


if __name__ == "__main__":
    unittest.main()
