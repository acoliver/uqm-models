import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from human_face.section_fit import COMMANDER, Profile, cage, fit


def small_mesh():
    vertices = np.array([
        [48.0, 1540.0, 90.0], [53.0, 1540.0, 90.0],
        [58.0, 1540.0, 90.0], [53.0, 1545.0, 95.0],
    ])
    faces = np.array([[0, 1, 3], [1, 2, 3]], dtype=np.int64)
    return vertices, faces


class SectionFitTests(unittest.TestCase):
    def test_commander_profile_contains_delivered_section_controls(self):
        self.assertIsInstance(COMMANDER, Profile)
        self.assertEqual(len(COMMANDER.stations), 12)
        self.assertEqual(COMMANDER.angle, (44.0, 1540.0))
        self.assertEqual(COMMANDER.chin, (138.0, 1510.0))
        self.assertEqual(COMMANDER.hinge, (38.0, 1587.0))
        self.assertEqual(COMMANDER.mastoid, (7.0, 1562.0))
        self.assertEqual(COMMANDER.sternum, (71.0, 1435.0))
        self.assertEqual((COMMANDER.jaw_flare, COMMANDER.jaw_depth, COMMANDER.scm),
                         (4.7, 4.1, 4.8))

    def test_cage_returns_finite_displacement_and_respects_allow_mask(self):
        vertices, _ = small_mesh()
        allowed = np.array([True, False, True, True])
        active, displacement = cage(vertices, allowed)
        self.assertEqual(active.shape, (len(vertices),))
        self.assertEqual(displacement.shape, vertices.shape)
        self.assertTrue(np.isfinite(displacement).all())
        self.assertFalse(active[1])
        np.testing.assert_array_equal(displacement[1], 0)
        self.assertTrue(active.any())

    def test_fit_respects_all_three_reference_bounds_and_locked_vertices(self):
        vertices, faces = small_mesh()
        previous = vertices.copy()
        previous[:, 0] -= 0.2
        fresh = vertices.copy()
        guarded = vertices.copy()
        allowed = np.array([True, True, False, True])
        result = fit(vertices, previous, fresh, faces, guarded, allowed)

        self.assertEqual(result.shape, vertices.shape)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_array_equal(result[~allowed], vertices[~allowed])
        edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
        active_edges = np.any(allowed[edges], axis=1)
        edges = edges[active_edges]
        final = np.linalg.norm(result[edges[:, 0]] - result[edges[:, 1]], axis=1)
        for reference in (guarded, previous, fresh):
            length = np.linalg.norm(reference[edges[:, 0]] - reference[edges[:, 1]], axis=1)
            ratio = np.divide(final, length, out=np.ones_like(final), where=length > 0)
            self.assertTrue(np.all(ratio >= 0.5 - 1e-5))
            self.assertTrue(np.all(ratio <= 1.5 + 1e-5))
        self.assertGreater(np.linalg.norm(result - vertices), 0)

    def test_fit_handles_degenerate_zero_length_edges_finitely(self):
        vertices = np.repeat([[53.0, 1540.0, 90.0]], 3, axis=0)
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        result = fit(vertices, vertices.copy(), vertices.copy(), faces,
                     vertices.copy(), np.ones(3, dtype=bool))
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_array_equal(result[0], result[1])
        np.testing.assert_array_equal(result[1], result[2])
        self.assertEqual(np.linalg.norm(result[0] - result[1]), 0)

    def test_fit_rejects_infeasible_reference_bounds(self):
        vertices, faces = small_mesh()
        fresh = vertices.mean(axis=0) + 10 * (vertices - vertices.mean(axis=0))
        with self.assertRaisesRegex(ValueError, "infeasible"):
            fit(vertices, vertices.copy(), fresh, faces, vertices.copy(),
                np.ones(len(vertices), dtype=bool))

    def test_fit_fails_closed_when_final_constrained_strain_is_out_of_bounds(self):
        vertices, faces = small_mesh()

        class Result:
            def __init__(self, x):
                self.x = x

        def violate_boundary(_objective, q, **_kwargs):
            invalid = q.copy()
            invalid[0] += 100.0
            return Result(invalid)

        with patch("human_face.section_fit.minimize", side_effect=violate_boundary):
            with self.assertRaisesRegex(RuntimeError, "strain"):
                fit(vertices, vertices.copy(), vertices.copy(), faces,
                    vertices.copy(), np.ones(len(vertices), dtype=bool))

    def test_fit_rejects_invalid_optimizer_result(self):
        vertices, faces = small_mesh()

        class Result:
            x = np.array([np.nan])

        with patch("human_face.section_fit.minimize", return_value=Result()):
            with self.assertRaisesRegex(RuntimeError, "optimizer"):
                fit(vertices, vertices.copy(), vertices.copy(), faces,
                    vertices.copy(), np.ones(len(vertices), dtype=bool))

    def test_fit_rejects_incompatible_mesh_shapes(self):
        vertices, faces = small_mesh()
        with self.assertRaisesRegex(ValueError, "shape"):
            fit(vertices, vertices[:-1], vertices, faces, vertices,
                np.ones(len(vertices), bool))


if __name__ == "__main__":
    unittest.main()
