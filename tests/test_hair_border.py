"""Contracts for the in-place ear, nape, and fringe border groom."""

import unittest

import numpy as np

from human_face.hair_border import flow


def _bundle(roots):
    points = np.repeat(np.asarray(roots, dtype=np.float32)[:, None, :], 30, axis=1)
    points[:, :, 1] += np.linspace(0, 5, 30, dtype=np.float32)
    return {
        "points": points,
        "lift": np.zeros((len(roots), 30), dtype=np.float32),
        "shade": np.ones(len(roots), dtype=np.float32),
    }


class HairBorderTests(unittest.TestCase):
    def test_ear_gap_is_covered_and_strands_project_outward_without_moving_roots(self):
        bundle = _bundle([[70, 1651, 20], [-70, 1651, 20], [20, 1660, 20]])
        roots = bundle["points"][:, 0].copy()
        original_id = id(bundle)

        result = flow(bundle, lambda z: 1635.0 - 0.12 * abs(z - 20.0))

        self.assertIsNone(result)
        self.assertEqual(id(bundle), original_id)
        np.testing.assert_array_equal(bundle["points"][:, 0], roots)
        for strand in (0, 1):
            path = bundle["points"][strand, 8:26]
            self.assertGreater(path[0, 1], path[-1, 1] + 5)
            self.assertGreater(path[-1, 1], 1633.)
            self.assertEqual(np.sign(path[:, 0]).mean(), np.sign(roots[strand, 0]))
            self.assertGreater(np.mean(np.abs(path[:, 0])), 70.5)
        np.testing.assert_array_equal(bundle["points"][2], _bundle([[20, 1660, 20]])["points"][0])

    def test_wave_families_separate_tips_and_preserve_initial_tangent(self):
        roots = [[x, 1690, 100.] for x in range(-28, -2)]
        bundle = _bundle(roots)
        old = bundle['points'].copy()
        flow(bundle, lambda z: 1635.)
        delta = bundle['points'] - old
        self.assertGreater(np.ptp(delta[:, -1, 0]), 6)
        self.assertGreater(np.ptp(delta[:, -1, 1]), 5)
        self.assertLess(np.abs(delta[:, 1]).max(), .1)

    def test_nape_tapers_and_front_fringe_has_lifted_irregular_groups(self):
        bundle = _bundle([[0, 1585, -72], [18, 1585, -72], [-26, 1640, 78], [24, 1640, 78]])
        roots = bundle["points"][:, 0].copy()

        flow(bundle, lambda z: 1635.0)

        np.testing.assert_array_equal(bundle["points"][:, 0], roots)
        nape = bundle["points"][:2, -1, 2] - roots[:2, 2]
        self.assertGreater(nape[0], nape[1])
        fringe_lift = bundle["points"][2:, 8:26, 1] - 1640.0
        self.assertGreater(np.ptp(fringe_lift), 1.0)
        self.assertLess(np.max(bundle["points"][:, :, 1]), 1750.9)
        self.assertLess(np.max(np.abs(bundle["points"][:, :, 0])), 85.0)
        self.assertGreater(np.min(bundle["points"][:, :, 2]), -79.7)


if __name__ == "__main__":
    unittest.main()
