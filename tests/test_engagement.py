import dataclasses
import unittest

import numpy as np
from human_face import orbit_material


class EngagementTests(unittest.TestCase):
    def setUp(self):
        self.detail = lambda points: (np.zeros(len(points)),) * 5
        self.shader = orbit_material.Portrait(
            self.detail, lambda *args: np.zeros(len(args[0])), None,
            None, None,
            expression=dataclasses.replace(orbit_material.NEUTRAL_EXPRESSION,
                                           engagement=1.),
        )

    def test_engagement_is_opt_in_and_part_of_expression(self):
        self.assertEqual(orbit_material.Expression().engagement, 0.)
        self.assertEqual(orbit_material.COMMANDER_EXPRESSION.engagement, 0.)
        self.assertEqual(dataclasses.replace(orbit_material.COMMANDER_EXPRESSION,
                                             engagement=1.).engagement, 1.)
        self.assertEqual(orbit_material.COMMANDER_EXPRESSION.mouth_corner_lift_mm, 1.95)

    def test_asymmetric_mouth_lift_reaches_corners_but_preserves_center(self):
        p = np.array([
            [-27., 1554., 112.], [-25., 1554., 112.],
            [-10., 1554., 112.], [0., 1554., 112.],
            [10., 1554., 112.], [25., 1554., 112.],
            [27., 1554., 112.],
        ])
        base = orbit_material.register(p)
        changed = self.shader._expression_uv(p, base, np.ones(len(p)), 0.)
        displacement = changed[:, 1] - base[:, 1]
        self.assertGreater(displacement[5], displacement[1])
        self.assertGreater(displacement[5], .5)
        self.assertGreater(displacement[1], .15)
        np.testing.assert_array_equal(displacement[2:5], 0.)

    def test_lower_lid_engagement_is_outer_only_and_iris_and_brow_are_untouched(self):
        p = np.array([
            [32., 1611., 112.], [40., 1611., 112.], [48., 1611., 112.],
            [54., 1611., 112.], [32., 1625., 112.], [48., 1640., 112.],
        ])
        base = orbit_material.register(p)
        changed = self.shader._expression_uv(p, base, np.ones(len(p)), 0.)
        displacement = changed[:, 1] - base[:, 1]
        self.assertAlmostEqual(displacement[2], .55, delta=.12)
        self.assertGreater(displacement[2], displacement[0])
        self.assertAlmostEqual(displacement[4], 0., delta=1e-8)
        self.assertAlmostEqual(displacement[5], 0., delta=1e-8)
        self.assertLess(abs(displacement[3]), .08)

    def test_engagement_respects_visibility_and_fades_smoothly_with_yaw(self):
        p = np.array([[48., 1611., 112.], [27., 1554., 112.]])
        uv = orbit_material.register(p)
        self.assertTrue(np.all(self.shader._expression_uv(
            p, uv, np.zeros(len(p)), 0.) == uv))
        frontal = self.shader._expression_uv(p, uv, np.ones(len(p)), 0.) - uv
        oblique = self.shader._expression_uv(p, uv, np.ones(len(p)), 50.) - uv
        profile = self.shader._expression_uv(p, uv, np.ones(len(p)), 90.) - uv
        self.assertGreater(np.linalg.norm(frontal), np.linalg.norm(oblique))
        np.testing.assert_array_equal(profile, np.zeros_like(profile))
        near = self.shader._expression_uv(p, uv, np.ones(len(p)), .01) - uv
        np.testing.assert_allclose(near, frontal, atol=1e-5)

    def test_engagement_preserves_narrow_iris_uv_monotonicity(self):
        y = np.linspace(1616., 1634., 721)
        p = np.column_stack((np.full_like(y, 32.), y, np.full_like(y, 112.)))
        uv = orbit_material.register(p)
        result = self.shader._expression_uv(p, uv, np.ones(len(y)), 0.)[:, 1]
        self.assertLess(np.max(np.diff(result)), 0.)
        self.assertTrue(np.all(np.isfinite(result)))
