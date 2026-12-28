import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

from human_face import strand_mesh, swept_hair, swept_light


class DividedSweepTests(unittest.TestCase):
    def test_nested_wave_families_lift_and_return_independently(self):
        roots = np.array([
            [-48., 82.], [-42., 83.], [-35., 82.], [-28., 84.],
            [-21., 83.], [-14., 82.], [-7., 83.], [0., 82.],
        ])
        t = np.linspace(0.0, 1.0, 30)[None, :]
        paths = np.zeros((len(roots), 30, 3), dtype=np.float64)
        paths[:, :, 0] = roots[:, :1]
        paths[:, :, 1] = 1680.0
        paths[:, :, 2] = roots[:, 1:2]

        swept_hair._divided_sweep(paths, roots[:, 0], roots[:, 1], t)

        np.testing.assert_allclose(paths[:, 0, 0], roots[:, 0])
        self.assertGreater(np.count_nonzero(np.ptp(paths[:, :, 0], axis=1) > 5.0), 4)
        self.assertGreater(np.count_nonzero(paths[:, 14, 1] > 1680.0), 3)
        self.assertGreater(np.ptp(paths[:7, -1, 0]), 12.0)
        self.assertGreater(np.ptp(paths[:7, -1, 1]), 5.0)
        # A deliberate center-forehead aperture remains between returning hooks.
        middle = np.abs(roots[:, 0] + 7.0) < 3.0
        self.assertLess(np.max(paths[middle, 14:27, 1]), 1683.0)

    def test_forelock_controls_can_lift_without_a_downward_tip_wedge(self):
        roots = np.array([[-42., 83.], [-34., 82.], [-26., 84.], [-18., 83.]])
        t = np.linspace(0.0, 1.0, 30)[None, :]
        paths = np.zeros((len(roots), 30, 3), dtype=np.float64)
        paths[:, :, 0] = roots[:, :1]
        paths[:, :, 1] = 1680.0
        paths[:, :, 2] = roots[:, 1:2]
        controls = dict(swept_hair.PRESETS[swept_hair.COMMANDER])
        controls.update(wave_lifts=(18.0, 14.0, 10.0, 8.0),
                        wave_drops=(0.0, 0.0, 0.0, 0.0),
                        wave_returns=(-5.0, -3.0, -1.0, 0.0))

        swept_hair._divided_sweep(paths, roots[:, 0], roots[:, 1], t, controls)

        self.assertGreater(float(np.median(paths[:, 14, 1] - 1680.0)), 5.0)
        self.assertGreater(float(np.median(paths[:, -1, 1] - 1680.0)), -1.0)
        self.assertGreater(float(np.ptp(paths[:, -1, 0])), 8.0)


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

    def test_fitted_center_crest_redirects_tips_up_and_back_without_moving_left_lock(self):
        uv = np.array([
            [9.0, 83.0], [10.0, 83.0], [11.0, 83.0],
            [-28.0, 82.0], [-24.0, 87.0], [-20.0, 92.0],
        ])
        roots = np.column_stack((uv[:, 0], np.full(len(uv), 1650.0), uv[:, 1]))
        points = np.repeat(roots[:, None, :], 30, axis=1).astype(np.float32)
        points[:, :, 1] -= np.linspace(0.0, 12.0, 30)[None, :]
        points[:, :, 2] += np.linspace(0.0, 8.0, 30)[None, :]
        bundle = {
            "points": points,
            "layer": np.zeros(len(uv), dtype=np.int8),
            "bc": np.tile([0.6, 0.2, 0.2], (len(uv), 1)),
            "width": np.ones(len(uv), dtype=np.float32),
            "shade": np.ones(len(uv), dtype=np.float32),
        }

        with mock.patch.object(
            swept_hair.scalp, "chart", return_value=(uv, np.ones(len(uv)))
        ):
            swept_hair._cohere_temple_tips(bundle)

        central_delta = bundle["points"][:3, -1] - roots[:3]
        left_delta = bundle["points"][3:, -1] - roots[3:]
        self.assertTrue(np.all(central_delta[:, 1] > 0.0), central_delta)
        self.assertTrue(np.all(central_delta[:, 2] < 0.0), central_delta)
        self.assertTrue(np.all(left_delta[:, 1] < 0.0), left_delta)
        self.assertTrue(np.all(left_delta[:, 2] > 0.0), left_delta)
        np.testing.assert_array_equal(bundle["points"][:, 0], roots.astype(np.float32))

    def test_center_crest_back_middle_control_changes_the_crest(self):
        uv = np.array([[9.0, 76.0]])
        roots = np.array([[9.0, 1650.0, 76.0]])
        original = np.repeat(roots[:, None, :], 30, axis=1).astype(np.float32)
        original[:, :, 1] -= np.linspace(0.0, 12.0, 30)[None, :]
        outputs = []
        for back_peak in (76.0, 90.0):
            bundle = {
                "points": original.copy(),
                "layer": np.zeros(1, dtype=np.int8),
                "bc": np.array([[0.6, 0.2, 0.2]]),
                "width": np.ones(1, dtype=np.float32),
                "shade": np.ones(1, dtype=np.float32),
            }
            controls = dict(swept_hair.PRESETS[swept_hair.COMMANDER])
            controls["center_crest_back"] = (65.0, back_peak, 102.0)
            with mock.patch.object(
                swept_hair.scalp, "chart", return_value=(uv, np.ones(1))
            ):
                swept_hair._cohere_temple_tips(bundle, controls)
            outputs.append(bundle["points"])
        self.assertGreater(np.max(np.abs(outputs[0] - outputs[1])), 1.0)

    def test_crest_buffer_is_local_and_leaves_the_root_fixed(self):
        roots = np.array([[9., 1690., 102.], [-48., 1690., 102.]])
        points = np.repeat(roots[:, None, :], 30, axis=1).astype(np.float32)
        bundle = {"points": points.copy()}
        def chart(p):
            return np.column_stack((p[:, 0], np.full(len(p), 83.))), None
        def unchart(uv, field):
            surface = np.column_stack((uv[:, 0], np.full(len(uv), 1690.), np.full(len(uv), 102.)))
            return surface, np.tile([0., 1., 0.], (len(uv), 1))
        with mock.patch.object(swept_hair.scalp, "chart", chart), \
                mock.patch.object(swept_hair.scalp, "unchart", unchart):
            swept_hair._buffer_center_crest(bundle, swept_hair.PRESETS[swept_hair.COMMANDER], None)
        np.testing.assert_array_equal(bundle['points'][:, 0], points[:, 0])
        np.testing.assert_array_equal(bundle['points'][1], points[1])
        self.assertGreater(bundle['points'][0, -1, 1] - roots[0, 1], 5.)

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
