import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from keelmove import performance


class NativePerformanceTests(unittest.TestCase):
    def setUp(self):
        self.motion = {
            "v": np.zeros((4, 3, 3), dtype=np.float32),
            "state": np.arange(4 * 2 * 8, dtype=np.float32).reshape(4, 2, 8),
        }
        self.source = {
            "v": np.zeros((3, 3, 3), dtype=np.float32),
            "indices": np.array([0, 2, 3], dtype=np.int32),
            "aperture": np.array([0.0, 0.4, 0.0], dtype=np.float32),
            "controls": np.array([[0, 0, 0, 0], [0, .2, .3, .1], [0, 0, 0, 0]], dtype=np.float32),
        }
        self.day = {"lilt_state": np.zeros((2, 8), dtype=np.float32), "names": np.array(["a", "b"])}

    def test_same_state_expression_delta_is_added_to_motion_and_preserves_other_frames(self):
        calls = []

        def native(day, controls):
            calls.append((day["lilt_state"].copy(), dict(controls)))
            base = np.broadcast_to(day["lilt_state"][:, None, :3].mean(axis=0), (3, 3)).copy()
            delta = np.full((3, 3), sum(controls.values()), dtype=np.float32)
            return base + delta, day["lilt_state"], self.day["names"]

        with patch.object(performance.expression, "_evaluate_native", side_effect=native), patch.object(
            performance.expression, "_studio_pose", side_effect=lambda vertices, state, names: vertices
        ):
            result = performance.apply_performance(
                self.day, self.motion, self.source, np.array([False, True, False])
            )

        self.assertEqual(len(calls), 2)
        np.testing.assert_array_equal(calls[0][0], self.motion["state"][2])
        np.testing.assert_array_equal(result["motion_v"][0], self.motion["v"][0])
        np.testing.assert_allclose(
            result["motion_v"][2], self.motion["v"][2] + result["weights"][1].sum(), atol=2e-6
        )
        np.testing.assert_array_equal(result["motion_v"][3], self.motion["v"][3])
        np.testing.assert_array_equal(result["v"][0], result["motion_v"][0])
        self.assertEqual(result["indices"].tolist(), [0, 2, 3])
        self.assertEqual(result["weights"].shape, (3, len(result["names"])))

    def test_closures_have_zero_jaw_and_blink_targets_are_explicit(self):
        weights = performance.expression_weights(
            np.array([0.0, .5, 0.0]),
            np.array([[0, 0, 0, 0], [0, .2, .3, .1], [0, 0, 0, 0]]),
            np.array([False, True, False]),
        )
        names = performance.EXPRESSION_NAMES
        self.assertEqual(weights[0, names.index("jawDrop")], 0.0)
        self.assertEqual(weights[2, names.index("jawDrop")], 0.0)
        self.assertGreater(weights[1, names.index("jawDrop")], 0.0)
        self.assertEqual(weights[1, names.index("eyesClosed_L")], 1.0)
        self.assertEqual(weights[1, names.index("eyesClosed_R")], 1.0)
        self.assertGreater(weights[1, names.index("lipPucker_L")], 0.0)
        self.assertGreater(weights[1, names.index("lipStretcher_L")], 0.0)
        self.assertGreater(weights[1, names.index("lipCornerPuller_L")], 0.0)
        self.assertTrue(np.all((weights >= 0) & (weights <= 1)))

    def test_expression_delta_follows_saved_head_rotation(self):
        self.motion["state"][1, 1, 3:7] = [0, 0, np.sqrt(.5), np.sqrt(.5)]
        source = {
            "indices": np.array([1]),
            "aperture": np.array([.5], dtype=np.float32),
            "controls": np.zeros((1, 4), dtype=np.float32),
        }

        def native(day, controls):
            state = day["lilt_state"]
            angle = 2 * np.arctan2(state[1, 5], state[1, 6])
            local = np.array([0, sum(controls.values()), 0], dtype=np.float32)
            rotated = np.array([
                np.cos(angle) * local[0] - np.sin(angle) * local[1],
                np.sin(angle) * local[0] + np.cos(angle) * local[1],
                local[2],
            ])
            vertices = np.broadcast_to(rotated, (3, 3)).copy()
            return vertices, state, self.day["names"]

        with patch.object(performance.expression, "_evaluate_native", side_effect=native), patch.object(
            performance.expression, "_studio_pose", side_effect=lambda vertices, state, names: vertices
        ):
            result = performance.apply_performance(self.day, self.motion, source, np.array([False]))

        np.testing.assert_allclose(result["motion_v"][1], np.broadcast_to([-0.16, 0, 0], (3, 3)), atol=1e-6)

    def test_blink_frame_schedule(self):
        blink = performance.blink_mask("003", 37)
        np.testing.assert_array_equal(np.flatnonzero(blink[:, 0]), [8, 9, 10, 11, 12, 13])
        self.assertEqual(tuple(blink[10]), (1.0, 1.0))
        self.assertGreater(blink[9, 0], blink[9, 1])
        self.assertGreater(blink[11, 1], blink[11, 0])
        self.assertGreater(blink[12, 1], blink[12, 0])
        blink = performance.blink_mask("040", 174)
        np.testing.assert_array_equal(
            np.flatnonzero(blink[:, 0]), [49, 50, 51, 52, 53, 54, 91, 92, 93, 94, 95, 96, 134, 135, 136, 137, 138, 139]
        )
        np.testing.assert_array_equal(np.flatnonzero(blink[:, 0] > 0), np.flatnonzero(blink[:, 1] > 0))
        self.assertTrue(np.all(blink <= 1.0))

    def test_expression_weights_preserve_exact_bilabial_closure_and_smooth_controls(self):
        aperture = np.array([0.0, 0.8, 0.0, 0.8, 0.0], dtype=np.float32)
        controls = np.array([
            [0, 0, 0, 0], [0, 1, 1, 1], [0, 0, 0, 0], [0, 1, 1, 1], [0, 0, 0, 0]
        ], dtype=np.float32)
        weights = performance.expression_weights(aperture, controls, np.zeros((5, 2)))
        jaw = weights[:, performance.EXPRESSION_NAMES.index("jawDrop")]
        self.assertEqual(jaw[2], 0.0)
        self.assertEqual(jaw[1], 0.256)
        self.assertEqual(jaw[3], 0.256)
        self.assertLess(weights[1, 1], 0.22)
        self.assertLess(weights[3, 1], 0.22)
        self.assertTrue(np.all(weights[[0, 2, 4], 1:7] == 0.0))

    def test_save_study_refuses_overwrite_and_supports_safe_subdirectory(self):
        result = {key: np.zeros((1,)) for key in ("v", "indices", "weights", "names", "blink")}
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            target = performance.resolve_study_directory(Path(directory), "timed")
            saved = performance.save_study("003", result, target)
            self.assertEqual(saved, target / "003.npz")
            with self.assertRaises(FileExistsError):
                performance.save_study("003", result, target)
            with self.assertRaises(ValueError):
                performance.resolve_study_directory(Path(directory), "../escape")


if __name__ == "__main__":
    unittest.main()
