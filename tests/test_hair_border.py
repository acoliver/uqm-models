"""Contracts for the in-place ear, nape, and fringe border groom."""

import unittest

import numpy as np

from human_face.hair_border import flow
from human_face import pinna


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

    def test_rear_ear_locks_follow_the_real_bilateral_rim_without_spikes(self):
        roots = [[side * 68.0, y, z]
                 for side in (-1, 1)
                 for y in range(1647, 1656)
                 for z in np.linspace(3.0, 8.0, 11)]
        bundle = _bundle(roots)

        flow(bundle, pinna.rim_height)

        tips = bundle["points"][:, -1]
        root_x = np.asarray(roots)[:, 0]
        for side in (-1, 1):
            side_tips = tips[root_x == side * 68.0]
            self.assertGreater(np.median(side_tips[:, 1]), 1631.0)
            self.assertLess(np.median(side_tips[:, 1]), 1637.0)
            self.assertGreater(np.min(side_tips[:, 1]), 1628.0)
            self.assertLess(np.max(side_tips[:, 1]), 1640.0)
            self.assertGreater(np.ptp(side_tips[:, 2]), 3.0)
            rim_peak = np.max(pinna.rim_height(np.linspace(-100.0, 150.0, 501)))
            gap = side_tips[:, 1] - (rim_peak - 6.0)
            self.assertGreater(np.median(gap), 2.5)
            self.assertLess(np.median(gap), 5.5)
            terminal = side_tips - bundle["points"][root_x == side * 68.0, -3]
            self.assertLess(np.median(terminal[:, 2]), -0.2)

    def test_fully_weighted_ear_locks_stagger_and_turn_rearward_at_the_rim(self):
        roots = [[side * 68.0, y, z]
                 for side in (-1, 1)
                 for y, z in zip(range(1648, 1654), (4., 10., 16., 22., 28., 34.))]
        bundle = _bundle(roots)
        bundle["width"] = np.full(len(roots), .1, dtype=np.float32)

        flow(bundle, lambda z: 1635.0 - 0.12 * np.abs(z - 20.0))

        paths = bundle["points"]
        tips = paths[:, -1]
        terminal = tips - paths[:, -3]
        self.assertGreater(np.ptp(tips[:, 2]), 12.0)
        self.assertFalse(np.isclose(tips[:, 2], 7.0, atol=.05).any())
        self.assertFalse(np.isclose(tips[:, 2], 29.0, atol=.05).any())
        self.assertLess(np.median(terminal[:, 2]), -0.2)
        self.assertGreater(np.count_nonzero(terminal[:, 2] < -0.2), len(roots) * 3 // 4)
        self.assertLess(np.max(bundle["width"]), .1)
        self.assertGreater(np.min(bundle["width"]), .085)
        np.testing.assert_array_equal(paths[:, 0], np.asarray(roots, dtype=np.float32))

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


    def test_sideburn_guard_hairs_are_short_contiguous_and_keep_roots(self):
        roots = [[side * 55.0, 1665.0 + row * 1.5, 42.0 + column * 1.2]
                 for side in (-1, 1) for row in range(5) for column in range(4)]
        bundle = _bundle(roots)
        original = bundle["points"].copy()

        flow(bundle, pinna.rim_height)

        paths = bundle["points"]
        np.testing.assert_array_equal(paths[:, 0], original[:, 0])
        delta = paths[:, -1] - original[:, -1]
        self.assertGreater(np.median(np.linalg.norm(delta, axis=1)), 1.0)
        self.assertLess(np.median(np.linalg.norm(delta, axis=1)), 12.0)
        for side in (-1, 1):
            selected = np.asarray(roots)[:, 0] == side * 55.0
            self.assertGreater(np.ptp(paths[selected, -1, 1]), 1.0)
            self.assertLess(np.max(np.abs(paths[selected, -1, 0])), 74.0)
        self.assertFalse(np.allclose(paths[:, -1], paths[0, -1]))

    def test_upper_preauricular_widths_blend_into_tapered_sideburn(self):
        roots = [[side * 68.0, y, z]
                 for side in (-1, 1)
                 for y in (1638., 1644., 1650., 1655.)
                 for z in (46., 52., 58., 64.)]
        bundle = _bundle(roots)
        bundle["width"] = np.full(len(roots), .08, dtype=np.float32)

        flow(bundle, pinna.rim_height)

        widths = bundle["width"].reshape(2, 4, 4)
        self.assertLess(float(np.median(widths[:, 2:, :])), .08)
        self.assertLess(float(np.median(widths[:, 3, :])),
                        float(np.median(widths[:, :2, :])))
        tips = bundle["points"][:, -1].reshape(2, 4, 4, 3)
        for side in tips:
            self.assertGreater(np.ptp(side[:, :, 1]), 1.0)
            self.assertGreater(np.ptp(side[:, :, 2]), 1.0)
        np.testing.assert_array_equal(bundle["points"][:, 0], np.asarray(roots, dtype=np.float32))

    def test_nape_rear_wave_forms_slanted_interlocking_tips_with_short_fade(self):
        roots = [[x, y, z]
                 for x in (-40., -30., -20., -10., 0., 10., 20., 30., 40.)
                 for y in (1570., 1580., 1590., 1600., 1610.)
                 for z in (-72., -66., -60., -54.)]
        bundle = _bundle(roots)
        bundle["width"] = np.full(len(roots), .025, dtype=np.float32)
        original = bundle["points"].copy()

        flow(bundle, lambda z: 1635.0)

        paths = bundle["points"]
        np.testing.assert_array_equal(paths[:, 0], original[:, 0])
        self.assertLess(float(np.median(bundle["width"])), .08)
        nape = paths[:, -1] - original[:, -1]
        self.assertGreater(np.ptp(nape[:, 0]), 1.0)
        self.assertGreater(np.ptp(nape[:, 2]), 1.0)
        self.assertGreater(np.ptp(paths[:, -1, 1]), 2.0)
        self.assertLess(float(np.median(np.linalg.norm(nape, axis=1))), 7.0)
        self.assertLess(float(np.max(np.abs(paths[:, 1] - original[:, 1]))), .1)

    def test_temple_flow_staggers_upper_roots(self):
        roots = [[side * 60.0, 1704.0 + row * 2.0, 82.0 + column * 3.0]
                 for side in (-1, 1) for row in range(5) for column in range(4)]
        bundle = _bundle(roots)
        bundle["width"] = np.full(len(roots), 0.1, dtype=np.float32)
        original = bundle["points"].copy()

        flow(bundle, pinna.rim_height)

        paths = bundle["points"]
        delta = paths[:, -1] - original[:, -1]
        self.assertGreater(np.median(np.linalg.norm(delta, axis=1)), 1.0)
        self.assertLess(np.median(np.linalg.norm(delta, axis=1)), 12.0)
        self.assertGreater(np.ptp(paths[:, -1, 1]), 1.0)
        self.assertTrue(np.all(np.abs(paths[:, :, 0]) > 55.0))
        self.assertLess(float(np.max(bundle["width"])), 0.1)
        self.assertGreater(float(np.min(bundle["width"])), 0.08)
        np.testing.assert_array_equal(paths[:, 0], original[:, 0])


class TemporalEdge(unittest.TestCase):
    def test_sideburn_transition_at_observed_lower_roots(self):
        # Sample the direction change from above the ear to the preauricular strip.
        roots = [[s*68.3, y, 54.] for s in (-1,1) for y in (1600.,1616.,1628.,1640.)]
        bundle = _bundle(roots)
        p = bundle['points']
        t = np.linspace(0.,1.,p.shape[1])
        p[:,:,1] = p[:,0,1:2] - np.tile([12.,10.,6.,3.],2)[:,None]*t
        p[:,:,2] -= np.tile([1.,3.,8.,13.],2)[:,None]*t
        original = p.copy()
        flow(bundle,pinna.rim_height)
        moved = bundle['points']
        np.testing.assert_array_equal(moved[:,:2], original[:,:2])
        for side in np.split(moved,2):
            dy = side[:,-1,1] - side[:,0,1]
            self.assertLess(dy[3], -7.)
            self.assertLess(dy[2], -9.)
            self.assertGreater(dy[0], -10.)
            self.assertGreater(np.min(side[:,-1,2]), 45.)


if __name__ == "__main__":
    unittest.main()
