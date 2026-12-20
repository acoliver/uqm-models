import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from human_face.fit import Observation, fit_identity, project_points
from human_face.fit_commander import ict_to_blender_space


def synthetic_case():
    rng = np.random.default_rng(71)
    base = rng.normal(size=(30, 3)) * np.array([0.4, 0.25, 0.55])
    identity = rng.normal(scale=0.035, size=(4, 30, 3))
    expression = rng.normal(scale=0.07, size=(2, 30, 3))
    truth = np.array([0.35, -0.22, 0.18, 0.12])
    observations = []
    for view, yaw in enumerate((0.0, 0.72, -0.58)):
        vertices = np.arange(30)
        neutral = base + np.tensordot(truth, identity, axes=1)
        posed = neutral + np.tensordot(np.array([0.28, -0.13]) * (view != 1), expression, axes=1)
        pixels = project_points(posed, yaw, scale=210 + view * 9, translation=(300 + 17 * view, 240 - 9 * view))
        confidence = np.ones(30)
        visible = np.ones(30, dtype=bool)
        if view == 1:
            visible[[2, 5, 7, 11, 18]] = False
            confidence[~visible] = 0
        pixels += rng.normal(scale=0.08, size=pixels.shape)
        observations.append(Observation(vertices, pixels, yaw=yaw, confidence=confidence, visible=visible,
                                        expression_basis=expression, expression_prior=0.5))
    return base, identity, observations, truth


def test_joint_multiview_fit_recovers_shared_neutral_identity_and_expression_separately():
    base, identity, observations, truth = synthetic_case()
    fit = fit_identity(base, identity, observations, identity_prior=0.01, iterations=12)
    assert fit.identity == pytest.approx(truth, abs=0.035)
    assert np.linalg.norm(fit.neutral_vertices - (base + np.tensordot(truth, identity, axes=1))) / np.sqrt(base.size) < 0.004
    assert len(fit.view_expressions) == 3
    assert np.linalg.norm(fit.view_expressions[0]) > 0.08
    assert np.linalg.norm(fit.view_expressions[1]) < 0.08
    assert fit.weighted_landmark_rmse < 0.35
    assert fit.identity_regularization > 0


def test_occluded_and_low_confidence_landmarks_do_not_bias_fit():
    base, identity, observations, truth = synthetic_case()
    corrupted = list(observations)
    obs = corrupted[2]
    pixels = obs.pixels.copy()
    pixels[:8] += 800
    confidence = obs.confidence.copy()
    confidence[:8] = 0.001
    corrupted[2] = Observation(obs.vertex_ids, pixels, yaw=obs.yaw, confidence=confidence,
                               visible=obs.visible, expression_basis=obs.expression_basis)
    fit = fit_identity(base, identity, corrupted, identity_prior=0.01, iterations=12)
    assert fit.identity == pytest.approx(truth, abs=0.04)


def test_held_out_view_is_scored_without_refitting_identity():
    base, identity, observations, truth = synthetic_case()
    fit = fit_identity(base, identity, observations[:2], identity_prior=0.01, iterations=12)
    score = fit.score_view(observations[2])
    assert score.landmark_count == int(observations[2].visible.sum())
    assert score.rmse < 8.0


def test_invalid_shapes_and_all_occluded_view_are_rejected():
    base, identity, observations, _ = synthetic_case()
    with pytest.raises(ValueError, match="visible landmarks"):
        fit_identity(base, identity, [Observation(np.arange(30), observations[0].pixels,
                     visible=np.zeros(30, dtype=bool))])
    with pytest.raises(ValueError, match="shape"):
        fit_identity(base, identity[:, :20], observations[:1])


def test_ict_to_blender_space_converts_translation_and_scale_once():
    ict_cm = np.array([[100.0, 250.0, -40.0], [-25.0, 75.0, 130.0]])
    np.testing.assert_allclose(ict_to_blender_space(ict_cm),
                               [[1.0, 0.4, 2.5], [-0.25, -1.3, 0.75]])


def test_projection_uses_blender_camera_orientation_and_ignores_profile_occlusion():
    model = np.array([[1.0, 0.0, 0.0], [0.0, -2.0, 0.0],
                      [0.0, 0.0, 3.0], [0.5, -1.0, 0.25]])
    front = project_points(model, yaw=0.0, scale=2.0, translation=(10.0, 20.0))
    np.testing.assert_allclose(front, [[12.0, 20.0], [10.0, 20.0], [10.0, 14.0], [11.0, 19.5]])
    profile = project_points(model, yaw=np.pi / 2, scale=1.0)
    np.testing.assert_allclose(profile[:, 0], [0.0, -2.0, 0.0, -1.0], atol=1e-12)
    obs = Observation(np.arange(4), profile, yaw=np.pi / 2,
                      visible=np.array([True, False, True, True]))
    assert obs.arrays()[0].tolist() == [0, 2, 3]


def test_held_out_expression_is_absolute_coefficient_not_residual_increment():
    base = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                     [0.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
    identity = np.zeros((0, 4, 3))
    expression = np.zeros((1, 4, 3))
    expression[0, :, 0] = [0.0, 0.1, 0.0, 0.3]
    posed = base + 0.7 * expression[0]
    obs = Observation(np.arange(4), project_points(posed, scale=100.0, translation=(20, 30)),
                      scale=100.0, translation=(20, 30), expression_basis=expression)
    fit = fit_identity(base, identity, [Observation(np.arange(4), project_points(
        base, scale=100.0, translation=(20, 30)))])
    assert fit.score_view(obs).rmse < 0.1


def test_second_identity_and_untrained_pose_are_scored_without_leaking_heldout_coefficients():
    rng = np.random.default_rng(203)
    base = rng.normal(scale=0.35, size=(36, 3))
    basis = rng.normal(scale=0.025, size=(5, 36, 3))
    expression = rng.normal(scale=0.04, size=(2, 36, 3))
    identity_truth = np.array([-0.25, 0.16, 0.31, -0.12, 0.08])
    neutral = base + np.tensordot(identity_truth, basis, axes=1)
    views = []
    for index, yaw in enumerate((0.0, 0.64, -0.77)):
        pose = np.array([0.22, -0.18]) if index != 2 else np.array([-0.32, 0.27])
        points = neutral + np.tensordot(pose, expression, axes=1)
        pixels = project_points(points, yaw, 185 + 13 * index, (250 + 12 * index, 190 - 7 * index))
        views.append(Observation(np.arange(len(base)), pixels, yaw=yaw, expression_basis=expression,
                                 expression_prior=0.05, name=f"view-{index}"))
    result = fit_identity(base, basis, views[:2], identity_prior=0.002, iterations=14)
    heldout = result.score_view(views[2])
    assert result.identity == pytest.approx(identity_truth, abs=0.08)
    assert heldout.rmse < 0.5
    assert result.view_expressions[0].shape == (2,)


def test_identity_coefficients_are_bounded_in_standardized_model_units():
    base = np.zeros((8, 3))
    basis = np.zeros((1, 8, 3))
    basis[0, :, 0] = np.linspace(-0.5, 0.5, 8)
    pixels = project_points(base + 30 * basis[0], scale=200.0, translation=(80, 50))
    observation = Observation(np.arange(8), pixels, scale=200.0, translation=(80, 50))
    result = fit_identity(base, basis, [observation], identity_prior=0.0, max_identity_coefficient=2.5)
    assert abs(result.identity[0]) <= 2.5
    assert result.identity[0] == pytest.approx(2.5, abs=1e-5)


def test_inferred_view_weight_reduces_its_influence_on_shared_identity():
    base = np.zeros((8, 3))
    basis = np.zeros((1, 8, 3))
    basis[0, :, 0] = np.linspace(-0.5, 0.5, 8)
    front = Observation(np.arange(8), project_points(base + 0.2 * basis[0], scale=100),
                       scale=100, translation=(0, 0), name="real-front")
    inferred = Observation(np.arange(8), project_points(base + 2.0 * basis[0], scale=100),
                           scale=100, translation=(0, 0), view_weight=0.05, name="inferred-profile")
    result = fit_identity(base, basis, [front, inferred], identity_prior=0.0)
    assert result.identity[0] < 0.4


def test_profile_mapping_selects_only_explicit_contour_landmarks():
    from human_face.fit_commander import profile_contour_indices

    indices = profile_contour_indices()
    assert indices
    assert set(indices).issubset({10, 152, 234, 454, 58, 172, 136, 150, 149, 176, 148,
                                  377, 400, 378, 379, 365, 397, 288, 361, 323})
    assert 33 not in indices and 263 not in indices and 1 not in indices
