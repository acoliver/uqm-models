import unittest

import numpy as np

from human_face.portrait_key import apply


class PortraitKey(unittest.TestCase):
    def test_zero_amount_is_exact_and_does_not_mutate_inputs(self):
        points = np.array([[-8.0, 1589.0, 112.0], [-42.0, 1600.0, 103.0]])
        normals = np.array([[0.0, 0.0, 1.0], [-0.65, 0.2, 0.7]])
        color = np.array([[176.0, 93.0, 60.0], [150.0, 90.0, 67.0]])
        before = points.copy(), normals.copy(), color.copy()

        result = apply(points, normals, 0.0, color, 0.0)

        np.testing.assert_array_equal(result, color)
        self.assertIsNot(result, color)
        for actual, expected in zip((points, normals, color), before):
            np.testing.assert_array_equal(actual, expected)

    def test_directional_warmth_softens_nose_and_strengthens_left_grazing_rim(self):
        points = np.array([
            [-8.0, 1589.0, 112.0],  # painted alar streak
            [-42.0, 1600.0, 103.0],  # viewer-left cheek/silhouette
            [42.0, 1600.0, 103.0],
            [0.0, 1420.0, 100.0],  # neck/body must remain untouched
        ])
        normals = np.array([
            [0.0, 0.0, 1.0], [-0.88, 0.1, 0.45], [0.88, 0.1, 0.45],
            [-0.88, 0.1, 0.45],
        ])
        color = np.array([
            [190.0, 91.0, 59.0], [150.0, 88.0, 65.0],
            [150.0, 88.0, 65.0], [150.0, 88.0, 65.0],
        ])

        result = apply(points, normals, 0.0, color, 1.0)

        self.assertLess(result[0, 0] - result[0, 1], color[0, 0] - color[0, 1])
        self.assertGreater(result[1, 0] - color[1, 0], result[2, 0] - color[2, 0])
        np.testing.assert_array_equal(result[3], color[3])
        self.assertFalse(np.array_equal(result, color))

    def test_eye_reflection_lift_is_soft_and_ears_remain_unchanged(self):
        points = np.array([
            [-32.0, 1625.0, 112.0],  # broad eye reflection zone
            [-84.0, 1597.0, 28.0],  # ear
        ])
        normals = np.tile([0.0, 0.0, 1.0], (2, 1))
        color = np.tile([100.0, 105.0, 110.0], (2, 1))

        result = apply(points, normals, 0.0, color, 1.0)

        self.assertGreater(result[0, 2], color[0, 2])
        self.assertLess(result[0, 2] - color[0, 2], 2.0)
        np.testing.assert_array_equal(result[1], color[1])

    def test_yaw_fades_smoothly_and_amount_is_bounded(self):
        point = np.array([[-42.0, 1600.0, 103.0]])
        normal = np.array([[-0.88, 0.1, 0.45]])
        color = np.array([[150.0, 88.0, 65.0]])
        front = apply(point, normal, 0.0, color, 0.75)
        near_profile = apply(point, normal, 70.0, color, 0.75)
        profile = apply(point, normal, 90.0, color, 0.75)
        overdriven = apply(point, normal, 0.0, color, 8.0)

        self.assertTrue(np.isfinite(overdriven).all())
        self.assertLess(np.linalg.norm(profile - color), np.linalg.norm(front - color))
        self.assertLess(np.linalg.norm(profile - color), np.linalg.norm(near_profile - color))
        self.assertTrue(np.all((overdriven >= 0.0) & (overdriven <= 255.0)))

    def test_rejects_mismatched_shapes_and_nonfinite_inputs(self):
        with self.assertRaises(ValueError):
            apply([[0.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]], 0.0, [[1.0, 2.0]], 1.0)
        with self.assertRaises(ValueError):
            apply([[np.nan, 0.0, 0.0]], [[0.0, 0.0, 1.0]], 0.0, [[1.0, 2.0, 3.0]], 1.0)


class FittedKey(unittest.TestCase):
    def test_visible_alar_depth_and_lip_lock(self):
        points = np.array([[-8.,1589.,157.],[-25.,1554.,147.],[-32.,1640.,120.]])
        n = np.tile([-.6,0.,.8],(3,1))
        c = np.tile([210.,110.,64.],(3,1))
        d = apply(points,n,0.,c,1.)-c
        np.testing.assert_array_equal(d[1:],0.)
        self.assertLess(d[0,0]-d[0,1], -6.)
