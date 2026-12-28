import dataclasses
import unittest

import numpy as np
from human_face import orbit_material


class ExpressionTests(unittest.TestCase):
    def setUp(self):
        def detail(points):
            return (np.zeros(len(points)),) * 5

        self.detail = detail
        self.points = np.array([
            [-38., 1628., 112.], [-32., 1638., 112.], [-32., 1610., 112.],
            [-20., 1556., 112.], [-8., 1556., 112.], [75., 1510., 80.],
            [0., 1450., 90.], [-38., 1628., 112.], [38., 1628., 112.],
            [0., 1556., 112.],
        ])
        self.normals = np.tile([0., 0., 1.], (len(self.points), 1))
        self.depth = np.zeros((1400, 1000))

    def shader(self, expression):
        return orbit_material.Portrait(
            self.detail, lambda *args: np.zeros(len(args[0])),
            lambda image, uv: np.tile(np.asarray(image, dtype=float), (len(uv), 1)),
            np.array([115., 78., 57.]), np.array([105., 70., 52.]),
            expression=expression,
        )

    def test_expression_is_frozen_and_neutral_default_preserves_legacy(self):
        expression = orbit_material.Expression()
        self.assertTrue(dataclasses.is_dataclass(expression))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            expression.aperture_increase_mm = 1.
        legacy = orbit_material.Portrait(self.detail, None, None, None, None)
        explicit = orbit_material.Portrait(self.detail, None, None, None, None,
                                           expression=expression)
        self.assertEqual(legacy.expression, orbit_material.NEUTRAL_EXPRESSION)
        np.testing.assert_array_equal(
            explicit.surface(self.points, self.normals, np.ones(len(self.points))),
            legacy.surface(self.points, self.normals, np.ones(len(self.points))),
        )

    def test_commander_expression_uses_reference_scale_and_separate_controls(self):
        expression = orbit_material.COMMANDER_EXPRESSION
        self.assertGreater(expression.aperture_increase_mm, 0.)
        self.assertGreater(expression.mouth_corner_lift_mm, 0.)
        self.assertGreater(expression.inner_brow_lowering_mm, 0.)
        self.assertGreater(expression.under_eye_fill, 0.)
        self.assertGreater(expression.chin_moderation, 0.)
        shaded = self.shader(expression).shade(
            self.points, self.normals, np.ones(len(self.points)), self.depth
        )
        self.assertEqual(shaded.shape, (len(self.points), 3))

    def test_expression_changes_eye_mouth_and_material_without_body_or_seam_effect(self):
        captured = []
        def sample(image, uv):
            captured.append(uv.copy())
            return np.tile(np.asarray(image, dtype=float), (len(uv), 1))

        def detail(points):
            return (np.zeros(len(points)),) * 5
        points = self.points
        neutral = orbit_material.Portrait(detail, lambda *args: np.zeros(len(args[0])),
                                          sample, np.array([115.,78.,57.]),
                                          np.array([105.,70.,52.]))
        fitted = dataclasses.replace(neutral, expression=orbit_material.Expression(
            aperture_increase_mm=1., mouth_corner_lift_mm=1.,
            inner_brow_lowering_mm=1., under_eye_fill=.5, chin_moderation=.5))
        base = neutral.shade(points, self.normals, np.ones(len(points)), self.depth)
        base_uv = captured[-1]
        result = fitted.shade(points, self.normals, np.ones(len(points)), self.depth)
        changed_uv = captured[-1]
        self.assertGreater(np.linalg.norm(changed_uv[:5] - base_uv[:5]), 0.)
        np.testing.assert_array_equal(changed_uv[-1], base_uv[-1])
        self.assertFalse(np.array_equal(result[2], base[2]))
        np.testing.assert_array_equal(result[6], base[6])

    def test_occlusion_and_profile_turn_suppress_expression_sampling(self):
        # Both signs must leave the away-side eye at its registered UVs.
        expression = orbit_material.Expression(aperture_increase_mm=1.0,
                                               inner_brow_lowering_mm=1.0)
        for yaw, away_x in ((60., 32.), (-60., -32.)):
            point = np.array([[away_x, 1628., 112.]])
            captured = []
            shader = orbit_material.Portrait(
                self.detail, lambda *args: np.zeros(len(args[0])),
                lambda image, uv: captured.append(uv.copy()) or np.tile(image, (len(uv), 1)),
                np.array([115.,78.,57.]), np.array([105.,70.,52.]),
                expression=expression,
            )
            shader.shade(point, np.array([[0.,0.,1.]]), np.ones(1), self.depth, yaw)
            expression_uv = captured[0]
            captured.clear()
            dataclasses.replace(shader, expression=orbit_material.NEUTRAL_EXPRESSION).shade(
                point, np.array([[0.,0.,1.]]), np.ones(1), self.depth, yaw
            )
            np.testing.assert_array_equal(expression_uv, captured[0])

        point = np.array([[-32., 1628., 112.]])
        captured = []
        shader = orbit_material.Portrait(
            self.detail, lambda *args: np.zeros(len(args[0])),
            lambda image, uv: captured.append(uv.copy()) or np.tile(image, (len(uv), 1)),
            np.array([115.,78.,57.]), np.array([105.,70.,52.]),
            expression=expression,
        )
        shader.shade(point, np.array([[0.,0.,1.]]), np.ones(1),
                     np.full_like(self.depth, 1.e6), 0.)
        expression_uv = captured[0]
        captured.clear()
        dataclasses.replace(shader, expression=orbit_material.NEUTRAL_EXPRESSION).shade(
            point, np.array([[0.,0.,1.]]), np.ones(1), np.zeros_like(self.depth), 0.
        )
        np.testing.assert_array_equal(expression_uv, captured[0])

    def test_iris_has_no_sampling_fold_or_jump_through_frontal_pose(self):
        y = np.linspace(1616., 1634., 721)
        p = np.column_stack((np.full_like(y, 32.), y, np.full_like(y, 112.)))
        uv = orbit_material.register(p)
        visible = np.ones(len(y))
        shader = self.shader(orbit_material.COMMANDER_EXPRESSION)
        offsets = [shader._expression_uv(p, uv, visible, angle)[:, 1] for angle in (-.01, 0., .01)]
        for column in offsets:
            self.assertLess(np.max(np.diff(column)), 0.)
        np.testing.assert_allclose(offsets[0], offsets[2], atol=1e-5)

    def test_hidden_mouth_and_orbits_have_no_expression_projection(self):
        p = self.points
        uv = orbit_material.register(p)
        shader = self.shader(orbit_material.COMMANDER_EXPRESSION)
        np.testing.assert_array_equal(shader._expression_uv(p, uv, np.zeros(len(p)), 0.), uv)

    def test_visible_features_shift_in_reference_sampling_direction(self):
        p = np.array([[32.,1629.,112.], [32.,1621.,112.], [15.,1640.,112.],
                      [25.,1554.,135.], [0.,1554.,145.]])
        uv = orbit_material.register(p)
        shader = self.shader(orbit_material.COMMANDER_EXPRESSION)
        delta = shader._expression_uv(p, uv, np.ones(len(p)), 0.) - uv
        np.testing.assert_array_equal(delta[:, 0], 0.)
        self.assertGreater(delta[0, 1], .25)
        self.assertLess(delta[1, 1], -.25)
        self.assertLess(delta[2, 1], -.75)
        self.assertGreater(delta[3, 1], .7)
        self.assertAlmostEqual(delta[4, 1], 0.)
