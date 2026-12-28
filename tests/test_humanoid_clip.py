"""Tests for clip limits, frame checks and clip export."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.humanoid import clip
from tools.humanoid.character import Character
from tools.humanoid.muscle import bind
from tests.test_humanoid_muscle import RECIPE, synthetic_body


def bound_muscles():
    vertices, faces, regions, landmarks, _ = synthetic_body()
    return bind(vertices, faces, regions, landmarks, json.loads(RECIPE.read_text())), vertices, landmarks


class Solver:
    """Stands in for a character whose solve either reaches its goal or does not."""

    def __init__(self, reached):
        self.reached, self.goals = reached, []

    def solve(self, goal, contact):
        self.goals.append((goal, contact))
        return {"pose": {"reached": self.reached}, "parameters": {"l_knee_bend": 1.0}}


class TestClip(unittest.TestCase):
    SIZES = {"l_biceps": 4., "l_triceps": 4.}

    def test_a_clip_limit_scales_the_raw_growth_and_asks_for_no_pose(self):
        layer, vertices, landmarks = bound_muscles()
        limit = np.linspace(0, 1, len(vertices))

        def never(offset):
            raise AssertionError("a clip limit must not be worked out again per pose")

        actual = layer.posed_offsets(self.SIZES, landmarks, never, limit)
        np.testing.assert_array_equal(actual, layer._raw_offsets(self.SIZES, landmarks) * limit[:, None])
        self.assertGreater(np.linalg.norm(actual, axis=1).max(), .001)

    def test_the_clip_limit_is_the_smallest_share_any_frame_leaves(self):
        layer, vertices, landmarks = bound_muscles()
        # Squeezing the skin towards its axis makes the limiter hold growth back by a different share in each frame.
        squeezes = [np.array([scale, 1, scale]) for scale in (1., .5, .25)]
        poses = [lambda offset, squeeze=squeeze: vertices * squeeze + offset for squeeze in squeezes]
        limit = layer.clip_limit(self.SIZES, [landmarks] * 3, poses)
        raw = np.linalg.norm(layer._raw_offsets(self.SIZES, landmarks), axis=1)
        grown = raw > 1e-9
        shares = [np.linalg.norm(layer.posed_offsets(self.SIZES, landmarks, pose), axis=1)[grown] / raw[grown] for pose in poses]
        np.testing.assert_allclose(limit[grown], np.min(shares, axis=0), atol=1e-12)
        self.assertTrue((limit[~grown] == 1).all())

    def test_a_bad_clip_limit_is_an_error(self):
        layer, vertices, landmarks = bound_muscles()
        for limit in (np.ones(3), np.full(len(vertices), 1.5), np.full(len(vertices), np.nan)):
            with self.assertRaises(ValueError):
                layer.posed_offsets(self.SIZES, landmarks, None, limit)

    def test_validate_frame_requires_contract_fields(self):
        with self.assertRaises(ValueError):
            clip.validate_frame({})
        with self.assertRaises(ValueError):
            clip.validate_frame({"contact": {"settled": True}, "crossings": {"after_contact": {}},
                                 "accepted": True})

    def test_a_goal_is_solved_and_an_unreached_one_is_refused(self):
        goal, solver = {"name": "bend"}, Solver(True)
        self.assertEqual(clip.solve_goal(solver, goal), {"l_knee_bend": 1.0})
        self.assertEqual(solver.goals, [(goal, False)])
        with self.assertRaisesRegex(ValueError, "bend"):
            clip.solve_goal(Solver(False), goal)


@unittest.skipUnless(os.environ.get("MHR_REPO") and os.environ.get("MHR_ASSETS"),
                     "MHR paths are required")
class TestCommanderClip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.humanoid.mhr_body import MHRBody
        from tools.humanoid.spec import load_spec
        root = Path(__file__).parents[1]
        cls.spec, _ = load_spec(root / "recipes/people/commander-humanoid.json")
        cls.body = MHRBody(os.environ["MHR_REPO"], os.environ["MHR_ASSETS"])
        cls.character = Character(cls.body, cls.spec,
                                  json.loads((root / "recipes/people/muscles-humanoid.json").read_text()))
        cls.goal = json.loads((root / "recipes/people/poses/knee-flexion.json").read_text())

    def test_knee_clip_gets_the_keys_it_needs_to_stay_within_two_millimetres(self):
        parameters = clip.solve_goal(self.character, self.goal)
        times = np.linspace(0, 1, 6)
        frames = [{name: float(time) * value for name, value in parameters.items()} for time in times]
        output = tempfile.NamedTemporaryFile(suffix=".glb", delete=False)
        output.close()
        try:
            result = clip.export_clip(self.character, frames, times, output.name, .002)
            self.assertLessEqual(result["largest_error_m"], .002)
            # Six even keys leave 2.16 mm in one interval, so keys have to be added, and only where needed.
            self.assertGreater(result["key_count"], 6)
            self.assertLess(result["key_count"], 11)
        finally:
            os.unlink(output.name)


if __name__ == "__main__":
    unittest.main()
