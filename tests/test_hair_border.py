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

    def test_ear_tips_are_staggered_in_a_spatially_coherent_fan(self):
        roots = [[side * 68.0, 1642.0 + row * 1.2, 10.0 + column * 2.0]
                 for side in (-1, 1) for row in range(18) for column in range(8)]
        bundle = _bundle(roots)

        flow(bundle, lambda z: 1635.0 - 0.12 * abs(z - 20.0))

        tips = bundle["points"][:, -1]
        for side in (-1, 1):
            selected = np.asarray(roots)[:, 0] == side * 68.0
            side_tips = tips[selected]
            self.assertGreater(np.ptp(side_tips[:, 1]), 4.5)
            self.assertGreater(np.ptp(side_tips[:, 2]), 5.0)
            gap = side_tips[:, 1] - (1635.0 - 0.12 * np.abs(side_tips[:, 2] - 20.0))
            self.assertGreater(np.min(gap), 0.8)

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

    def test_frontal_wave_descends_from_an_arched_root_and_turns_out(self):
        from human_face import swept_hair
        roots = [[x, y, 113.] for x in range(-17, 2) for y in range(1693, 1702)]
        bundle = _bundle(roots)
        bundle.update(layer=np.zeros(len(roots)), width=np.full(len(roots), .1),
                      bc=np.full((len(roots), 3), 1./3))
        swept_hair._cohere_temple_tips(bundle)
        flow(bundle, lambda z: 1635.)
        paths = bundle['points']
        tips = paths[:, -1]
        left = (tips[:, 0] < -43) & (tips[:, 1] < 1680)
        self.assertGreater(left.sum(), 25)
        self.assertGreater(np.ptp(tips[left, 1]), 8)
        self.assertGreater(np.median(paths[left, -5, 0] - tips[left, 0]), 7.5)
        self.assertTrue((paths[left, 7, 1] > paths[left, 0, 1]).all())
        np.testing.assert_array_equal(paths[:, 0], roots)

    def test_fitted_projected_forelock_keeps_descending_sweep_and_outward_turn(self):
        from human_face import swept_hair
        roots = [[x, y, 113.] for x in range(-17, 2) for y in range(1693, 1702)]
        bundle = _bundle(roots)
        bundle.update(layer=np.zeros(len(roots)), width=np.full(len(roots), .1),
                      bc=np.full((len(roots), 3), 1./3))

        swept_hair._cohere_temple_tips(bundle)
        flow(bundle, lambda z: 1635.)
        screen = np.stack((-bundle['points'][:, :, 0],
                           -bundle['points'][:, :, 1]), axis=-1)
        roots_screen, tips_screen = screen[:, 0], screen[:, -1]
        left_sweep = tips_screen[:, 0] > roots_screen[:, 0] + 35.0
        descending = tips_screen[:, 1] > roots_screen[:, 1] + 5.0
        outward = tips_screen[:, 0] > screen[:, -5, 0] + 7.5
        self.assertGreater(np.count_nonzero(left_sweep & descending & outward), 25)
        self.assertGreater(np.ptp(tips_screen[left_sweep, 1]), 8.0)
        np.testing.assert_array_equal(bundle['points'][:, 0], roots)

    def test_front_locks_form_interleaved_bent_families_with_broken_tips(self):
        roots = []
        for family in range(4):
            for strand in range(6):
                roots.append([
                    -32.0 + family * 6.4 + (strand % 3) * 0.7,
                    1682.0 + (strand // 3) * 3.0,
                    64.0 + family * 6.0 + (strand % 2) * 1.2,
                ])
        bundle = _bundle(roots)
        original = bundle["points"].copy()

        flow(bundle, lambda z: 1635.0)

        path = bundle["points"]
        np.testing.assert_array_equal(path[:, 0], original[:, 0])
        np.testing.assert_allclose(path[:, 2], original[:, 2], atol=0.15)
        tip_offset = path[:, -1] - original[:, -1]
        self.assertGreater(np.ptp(tip_offset[:, 0]), 10.0)
        self.assertGreater(np.ptp(tip_offset[:, 1]), 4.0)
        self.assertGreater(np.ptp(tip_offset[:, 2]), 1.0)
        bend = path[:, 17] - (path[:, 9] + path[:, 25]) * 0.5
        self.assertGreater(np.ptp(bend[:, 0]), 1.0)
        self.assertGreater(np.ptp(bend[:, 1]), 1.0)
        self.assertGreater(np.mean(np.linalg.norm(tip_offset, axis=1)), 3.0)


if __name__ == "__main__":
    unittest.main()
