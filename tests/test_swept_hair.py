import tempfile
import unittest
from pathlib import Path

import numpy as np

from human_face import strand_mesh, swept_hair, swept_light


class SweptHairTests(unittest.TestCase):
    @staticmethod
    def synthetic_scalp():
        theta = np.linspace(0.25, 1.05, 5)
        azimuth = np.linspace(-0.32, 0.32, 9)
        vertices = np.array([
            [
                82.0 * np.sin(angle) * np.sin(side),
                1630.0 + 103.0 * np.cos(angle),
                34.0 + 98.0 * np.sin(angle) * np.cos(side),
            ]
            for angle in theta
            for side in azimuth
        ])
        faces = []
        width = len(azimuth)
        for row in range(len(theta) - 1):
            for column in range(width - 1):
                first = row * width + column
                faces.extend([
                    [first, first + width, first + 1],
                    [first + 1, first + width, first + width + 1],
                ])
        return vertices, np.asarray(faces, dtype=np.int64)

    def test_style_is_deterministic_attached_and_has_all_three_layers(self):
        vertices, faces = self.synthetic_scalp()
        with tempfile.TemporaryDirectory() as directory:
            mesh = Path(directory) / "scalp.npz"
            np.savez(mesh, trial_mm=vertices, faces=faces)
            first = swept_hair.style(mesh, rate=1.0)
            second = swept_hair.style(mesh, rate=1.0)

        self.assertEqual(set(first), {"points", "ids", "bc", "width", "layer", "lift", "shade", "silver"})
        self.assertEqual(first["points"].shape[1:], (30, 3))
        self.assertEqual(set(np.unique(first["layer"])), {0, 1, 2})
        for key in first:
            np.testing.assert_array_equal(first[key], second[key], err_msg=key)
        self.assertTrue(np.isfinite(first["points"]).all())
        self.assertTrue(np.all(first["ids"] >= 0))
        self.assertTrue(np.all(first["ids"] < len(faces)))
        np.testing.assert_allclose(first["bc"].sum(axis=1), 1.0, atol=1e-12)
        attached = np.einsum("ij,ijk->ik", first["bc"], vertices[faces[first["ids"]]])
        np.testing.assert_array_equal(first["points"][:, 0], attached.astype(np.float32))

    def test_collision_filter_ignores_root_contact_and_detects_inward_departure(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        roots = np.array([[0.2, 0.2, 0.0]])
        points = np.zeros((2, 30, 3), dtype=np.float32)
        points[:, 0] = roots
        points[0, :, 2] = np.linspace(0.0, 1.0, 30)
        points[1, :, 2] = np.linspace(0.0, -1.0, 30)
        ids = np.zeros(2, dtype=np.int64)
        bc = np.array([[0.6, 0.2, 0.2], [0.6, 0.2, 0.2]])

        np.testing.assert_array_equal(
            strand_mesh.collision_mask(points, ids, bc, vertices, faces),
            [False, True],
        )

    def test_fiber_colors_and_radii_match_sienna_formula_contract(self):
        points = np.array([
            [[20, 1660, 50], [21, 1664, 53], [23, 1667, 55]],
            [[-20, 1662, 48], [-19, 1665, 50], [-18, 1668, 51]],
        ], dtype=np.float32)
        hair = {
            "points": points,
            "lift": np.full((2, 3), 4.0, dtype=np.float32),
            "bc": np.array([[0.2, 0.3, 0.5], [0.4, 0.1, 0.5]]),
            "shade": np.array([0.9, 1.1], dtype=np.float32),
            "width": np.array([0.14, 0.12], dtype=np.float32),
            "silver": np.array([False, True]),
        }
        colors, radii = swept_light.fibers(points, hair, yaw=15.0, scale=2.0)
        self.assertEqual(colors.shape, points.shape)
        self.assertEqual(radii.shape, points.shape[:2])
        self.assertTrue(np.isfinite(colors).all())
        self.assertTrue(np.isfinite(radii).all())
        self.assertGreater(colors[0, 0, 0], colors[0, 0, 2])
        self.assertGreater(radii[0, 1], radii[0, 2])
        np.testing.assert_allclose(radii[:, 0], hair["width"] * 2.0 * 0.1)


if __name__ == "__main__":
    unittest.main()
