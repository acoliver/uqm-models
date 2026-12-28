import unittest

import numpy as np

from human_face.landmark_grid import compare, project, similarity


class SimilarityTests(unittest.TestCase):
    def test_recovers_known_rotation_scale_and_translation(self):
        source = np.array([[1.0, 2.0], [4.0, 2.0]])
        angle = np.deg2rad(90.0)
        scale = 2.0
        linear = scale * np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        translation = np.array([5.0, -3.0])
        target = source @ linear.T + translation

        matrix = similarity(source, target)

        np.testing.assert_allclose(matrix[:2, :2], linear, atol=1e-12)
        np.testing.assert_allclose(matrix[:2, 2], translation, atol=1e-12)
        np.testing.assert_array_equal(matrix[2], [0.0, 0.0, 1.0])
        self.assertGreater(np.linalg.det(matrix[:2, :2]), 0.0)
        np.testing.assert_allclose(project(source, matrix), target, atol=1e-12)

    def test_handles_arbitrarily_rotated_anchor_pairs(self):
        source = np.array([[0.0, 0.0], [0.0, 2.0]])
        target = np.array([[3.0, 4.0], [1.0, 4.0]])

        matrix = similarity(source, target)

        np.testing.assert_allclose(project(source, matrix), target, atol=1e-12)
        np.testing.assert_allclose(matrix[:2, :2].T @ matrix[:2, :2], np.eye(2))

    def test_rejects_invalid_anchor_shapes_and_coincident_points(self):
        for source, target in (
            (np.zeros((2, 3)), np.zeros((2, 3))),
            (np.zeros((3, 2)), np.zeros((3, 2))),
            (np.zeros((2, 2)), np.array([[0.0, 0.0], [1.0, 0.0]])),
            (np.array([[0.0, 0.0], [1.0, 0.0]]), np.zeros((2, 2))),
        ):
            with self.subTest(source=source, target=target):
                with self.assertRaises(ValueError):
                    similarity(source, target)

    def test_rejects_nonfinite_values(self):
        with self.assertRaises(ValueError):
            similarity(np.array([[0.0, 0.0], [np.inf, 1.0]]), np.ones((2, 2)))


class CompareTests(unittest.TestCase):
    def test_aligns_candidate_and_reports_signed_residuals(self):
        reference = np.array(
            [[0.0, 0.0], [4.0, 0.0], [1.0, 2.0], [3.0, 1.0]]
        )
        angle = np.deg2rad(30.0)
        linear = 1.5 * np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        translation = np.array([-2.0, 7.0])
        expected_aligned = reference.copy()
        expected_aligned[2] += [0.5, -0.25]
        expected_aligned[3] += [-0.2, 0.4]
        candidate = (expected_aligned - translation) @ np.linalg.inv(linear).T

        result = compare(reference, candidate, anchors=(0, 1))
        expected_delta = expected_aligned - reference

        np.testing.assert_allclose(result["aligned"], expected_aligned, atol=1e-12)
        np.testing.assert_allclose(result["delta"], expected_delta, atol=1e-12)
        expected_distance = np.linalg.norm(expected_delta, axis=1)
        np.testing.assert_allclose(result["distance"], expected_distance, atol=1e-12)
        np.testing.assert_allclose(result["fraction"], expected_distance / 4.0, atol=1e-12)
        self.assertEqual(result["matrix"].shape, (3, 3))
        self.assertTrue(all(isinstance(value, np.ndarray) for value in result.values()))

    def test_preserves_inputs(self):
        reference = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.0]])
        candidate = reference + [3.0, -2.0]
        reference_before = reference.copy()
        candidate_before = candidate.copy()

        compare(reference, candidate, anchors=(0, 1))

        np.testing.assert_array_equal(reference, reference_before)
        np.testing.assert_array_equal(candidate, candidate_before)

    def test_rejects_invalid_shapes_values_and_anchor_indices(self):
        valid = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.0]])
        invalid_cases = (
            (valid, valid[:2], (0, 1)),
            (np.array([[0.0, 0.0], [np.nan, 1.0], [1.0, 1.0]]), valid, (0, 1)),
            (valid, valid, (1, 1)),
            (valid, valid, (-1, 1)),
            (valid, valid, (0, 3)),
            (valid, valid, (0.5, 1)),
            (valid, valid, (0,)),
        )
        for reference, candidate, anchors in invalid_cases:
            with self.subTest(anchors=anchors):
                with self.assertRaises(ValueError):
                    compare(reference, candidate, anchors=anchors)

    def test_rejects_coincident_eye_anchors(self):
        reference = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
        candidate = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.0]])
        with self.assertRaises(ValueError):
            compare(reference, candidate, anchors=(0, 1))


if __name__ == "__main__":
    unittest.main()
