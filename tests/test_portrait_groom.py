import tempfile
import unittest
from pathlib import Path

import numpy as np

from human_face.fiber_light import fibers
from human_face.groom import style
from human_face.scalp import chart, smooth


class PortraitGroom(unittest.TestCase):
    def test_scalp_chart_and_smoothing(self):
        points = np.array([[0.0, 1630.0, 34.0], [41.0, 1630.0, 34.0]])
        uv, radius = chart(points)
        self.assertEqual(uv.shape, (2, 2))
        self.assertEqual(radius.shape, (2,))
        np.testing.assert_allclose(uv[0], [0.0, 0.0])
        self.assertTrue(np.isfinite(uv).all())
        np.testing.assert_allclose(smooth(np.array([-1.0, 0.0, 0.5, 1.0, 2.0])),
                                   [0.0, 0.0, 0.5, 1.0, 1.0])

    def test_fiber_light_returns_finite_colors_and_tapered_radii(self):
        points = np.array([
            [[20.0, 1660.0, 50.0], [21.0, 1664.0, 53.0], [23.0, 1667.0, 55.0]],
            [[-20.0, 1662.0, 48.0], [-19.0, 1665.0, 50.0], [-18.0, 1668.0, 51.0]],
        ], dtype=np.float32)
        hair = {
            "points": points,
            "lift": np.full((2, 3), 4.0, dtype=np.float32),
            "bc": np.array([[0.2, 0.3, 0.5], [0.4, 0.1, 0.5]]),
            "shade": np.array([0.9, 1.1], dtype=np.float32),
            "width": np.array([0.14, 0.12], dtype=np.float32),
            "silver": np.array([False, True]),
        }
        color, radius = fibers(points, hair, yaw=15.0, scale=2.0)
        self.assertEqual(color.shape, points.shape)
        self.assertEqual(radius.shape, points.shape[:2])
        self.assertTrue(np.isfinite(color).all())
        self.assertTrue(np.isfinite(radius).all())
        self.assertTrue(np.all(radius >= 0.0))
        self.assertGreater(radius[0, 1], radius[0, 2])

    def test_style_builds_deterministic_attached_layers_on_synthetic_scalp(self):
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
        faces = np.asarray(faces, dtype=np.int64)

        with tempfile.TemporaryDirectory() as directory:
            mesh_path = Path(directory) / "synthetic-scalp.npz"
            np.savez(mesh_path, trial_mm=vertices, faces=faces)
            first = style(mesh_path)
            second = style(mesh_path)

        self.assertGreater(len(first["points"]), 0)
        self.assertEqual(faces.shape[1], 3)
        self.assertTrue(np.all((faces >= 0) & (faces < len(vertices))))
        self.assertTrue(np.all(np.linalg.norm(
            np.cross(
                vertices[faces[:, 1]] - vertices[faces[:, 0]],
                vertices[faces[:, 2]] - vertices[faces[:, 0]],
            ),
            axis=1,
        ) > 0.0))
        for array in first.values():
            self.assertTrue(np.isfinite(array).all())
        for key in first:
            np.testing.assert_array_equal(first[key], second[key], err_msg=key)

        self.assertEqual(set(np.unique(first["layer"])), {0, 1, 2})
        self.assertTrue(np.all(first["ids"] >= 0))
        self.assertTrue(np.all(first["ids"] < len(faces)))
        self.assertTrue(np.all(first["bc"] >= 0.0))
        np.testing.assert_allclose(first["bc"].sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
        attached = np.einsum(
            "ij,ijk->ik", first["bc"], vertices[faces[first["ids"]]]
        )
        np.testing.assert_array_equal(first["points"][:, 0], attached.astype(np.float32))

    def test_style_rejects_archive_without_required_mesh_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            mesh_path = Path(directory) / "invalid.npz"
            np.savez(mesh_path, vertices=np.zeros((3, 3)))
            with self.assertRaisesRegex(ValueError, "trial_mm.*faces"):
                style(mesh_path)


if __name__ == "__main__":
    unittest.main()
