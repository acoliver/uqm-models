

def test_calibrated_scale_nuisance_is_bounded_and_known_3d_fraction_sets_its_estimate():
    from tools.human_body import ProjectedSegmentView, fit_projected_proportions

    view = ProjectedSegmentView("scale-calibration", {"shoulder_elbow": (124.0, 1.0)},
                                scale_px_per_m=400.0,
                                projected_fraction={"shoulder_elbow": 0.8},
                                scale_bounds_px_per_m=(350.0, 500.0))
    result = fit_projected_proportions([view], {"shoulder_elbow": 0.31}, relative_bounds=0.15)
    nuisance = result.measurements["shoulder_elbow"]["view_nuisance_fits"][0]
    assert nuisance["optimized_camera_scale_px_per_m"] == pytest.approx(500.0)
    assert nuisance["scale_bound_active"] is True


def test_projected_segment_is_only_a_lower_bound_and_keeps_template_when_depth_is_unknown():
    from tools.human_body import ProjectedSegmentView, fit_projected_proportions

    prior = {"shoulder_elbow": 0.31}
    views = [ProjectedSegmentView("crossed", {"shoulder_elbow": (0.195, 0.95)}, scale_px_per_m=1.0)]
    fit = fit_projected_proportions(views, priors=prior, relative_bounds=0.15)
    assert fit.lengths["shoulder_elbow"] == pytest.approx(0.31)
    detail = fit.measurements["shoulder_elbow"]
    assert detail["projected_lower_bound_m"] == pytest.approx(0.195)
    assert detail["depth_observable"] is False
    assert detail["identity_scope"] == "shared-template"


def test_same_identity_held_out_novel_pose_uses_camera_scale_and_depth_without_leakage():
    from tools.human_body import ProjectedSegmentView, fit_projected_proportions

    truth = 0.31
    views = [
        ProjectedSegmentView("crossed-reference", {"shoulder_elbow": (0.195, 0.95)},
                             scale_px_per_m=1.0, held_out=False),
        ProjectedSegmentView("novel-reach-held-out", {"shoulder_elbow": (0.248, 0.95)},
                             scale_px_per_m=1.0, projected_fraction={"shoulder_elbow": 0.8},
                             held_out=True, identity="commander-A"),
    ]
    fit = fit_projected_proportions(views, priors={"shoulder_elbow": truth}, relative_bounds=0.15)
    held = fit.held_out[0]
    assert held["identity"] == "commander-A"
    assert held["pose_id"] == "novel-reach-held-out"
    assert held["predicted_projected_m"] == pytest.approx(truth * 0.8)
    assert held["observed_projected_m"] == pytest.approx(0.248)
    assert fit.lengths["shoulder_elbow"] == pytest.approx(truth)


def test_other_identity_is_scored_separately_and_cannot_train_shared_fit():
    from tools.human_body import ProjectedSegmentView, fit_projected_proportions

    views = [
        ProjectedSegmentView("commander-crossed", {"shoulder_elbow": (0.195, 1.0)},
                             scale_px_per_m=1.0, identity="commander-A"),
        ProjectedSegmentView("other-person", {"shoulder_elbow": (0.40, 1.0)},
                             scale_px_per_m=1.0, held_out=True, identity="person-B"),
    ]
    fit = fit_projected_proportions(views, priors={"shoulder_elbow": 0.31}, relative_bounds=0.15)
    assert fit.lengths["shoulder_elbow"] == pytest.approx(0.31)
    assert fit.held_out[0]["identity"] == "person-B"
    assert fit.held_out[0]["training_identity"] == "commander-A"
    assert fit.held_out[0]["used_for_fit"] is False


def test_high_folded_projection_does_not_collapse_rest_arm_and_bad_controls_reject():
    from tools.human_body import ProjectedSegmentView, fit_projected_proportions, validate_pose_controls

    views = [ProjectedSegmentView("folded", {"shoulder_elbow": (0.025, 1.0)},
                                  scale_px_per_m=1.0, identity="commander-A")]
    fit = fit_projected_proportions(views, priors={"shoulder_elbow": 0.31}, relative_bounds=0.15)
    assert fit.lengths["shoulder_elbow"] == pytest.approx(0.31)
    with pytest.raises(ValueError, match="unknown rig bone"):
        validate_pose_controls({"missing_bone": [0.0, 0.0, 0.0]}, {"upperarm_l", "lowerarm_l"})
    assert validate_pose_controls({"upperarm_l": [0.0, 0.2, 0.0]},
                                  {"upperarm_l", "lowerarm_l"})

import numpy as np
import pytest

from tools.human_body import Camera, LandmarkView, fit_shared_proportions, project_landmark, rotate_point, solve_two_bone


def test_proportion_deformation_applies_weighted_segment_scale_and_preserves_hand():
    from tools.human_body import deform_proportions

    vertices = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0],
                         [0.2, 0.0, 1.0]])
    result = deform_proportions(vertices, [{"head": [0, 0, 0], "tail": [0, 0, 1],
                                             "target_length": 1.2,
                                             "weights": [0.0, 1.0, 1.0, 0.0]}])
    assert np.allclose(result[0], vertices[0])
    assert np.allclose(result[1], [0, 0, 0.6])
    assert np.allclose(result[2], [0.0, 0.0, 1.2])
    assert np.allclose(result[3], vertices[3])


def test_proportion_blending_preserves_shared_joint_and_uses_held_out_truth():
    from tools.human_body import deform_proportions

    vertices = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]])
    segments = [
        {"head": [0, 0, 0], "tail": [0, 0, 1], "target_length": 1.1,
         "weights": [1.0, 0.5, 0.0]},
        {"head": [0, 0, 1], "tail": [0, 0, 2], "target_length": 0.9,
         "weights": [0.0, 0.5, 1.0]},
    ]
    fitted = deform_proportions(vertices, segments)
    assert np.allclose(fitted[1], [0, 0, 1.05], atol=1e-12)
    assert np.allclose(fitted[0], [0, 0, 0])
    assert np.allclose(fitted[2], [0, 0, 1.9])
    changed = deform_proportions(vertices, [{**segments[0], "target_length": 1.2}, segments[1]])
    assert not np.allclose(changed, fitted)


def test_landmark_ik_uses_detected_elbow_and_flags_hidden_wrist_prior():
    from tools.human_body import fit_landmark_pose

    fitted = fit_landmark_pose(
        shoulder=[0.0, 0.0, 0.0], elbow=[0.25, 0.0, 0.15], wrist=[0.40, 0.0, 0.0],
        shoulder_confidence=0.95, elbow_confidence=0.8, wrist_confidence=0.05,
        upper_length=0.30, forearm_length=0.25,
        prior_wrist=[0.38, 0.0, 0.02], prior_elbow=[0.22, 0.0, 0.12])
    assert fitted["used_prior"]["wrist"] is True
    assert fitted["used_prior"]["elbow"] is False
    assert fitted["confidence"]["wrist"] == 0.05
    assert np.isclose(np.linalg.norm(np.asarray(fitted["elbow"]) - fitted["shoulder"]), 0.30)
    assert np.isclose(np.linalg.norm(np.asarray(fitted["wrist"]) - fitted["elbow"]), 0.25)
    assert fitted["observed_residuals_m"]["elbow"] > 0


def test_fitted_landmarks_reproject_using_each_view_camera():
    from tools.human_body import fit_landmark_pose

    pose = fit_landmark_pose(
        shoulder=[0, 0, 0], elbow=[0.25, 0, 0.15], wrist=[0.4, 0, 0],
        shoulder_confidence=1, elbow_confidence=1, wrist_confidence=1,
        upper_length=0.30, forearm_length=0.25,
        camera=Camera(scale=240.0, center=(320, 400), yaw=0.2, pitch=-0.1))
    camera = Camera(scale=240.0, center=(320, 400), yaw=0.2, pitch=-0.1)
    projected = project_landmark(pose["wrist"], camera)
    assert projected.shape == (2,)
    assert np.all(np.isfinite(projected))
    assert pose["projection_px"]["wrist"] == pytest.approx(projected.tolist())

def test_camera_projection_is_independent_per_view():
    point = np.array([1.0, 2.0, 3.0])
    front = Camera(scale=100.0, center=(320.0, 240.0))
    side = Camera(scale=80.0, center=(100.0, 200.0), yaw=np.pi / 2)
    assert np.allclose(project_landmark(point, front), [420.0, 440.0])
    assert np.allclose(project_landmark(point, side), [340.0, 360.0])



def test_landmark_ik_requires_and_records_hidden_shoulder_prior():
    from tools.human_body import fit_landmark_pose

    with pytest.raises(ValueError, match="explicit prior"):
        fit_landmark_pose([0, 0, 0], [0.25, 0, 0.1], [0.4, 0, 0],
                          0.1, 1.0, 1.0, 0.3, 0.25)
    result = fit_landmark_pose([0, 0, 0], [0.25, 0, 0.1], [0.4, 0, 0],
                               0.1, 1.0, 1.0, 0.3, 0.25,
                               prior_shoulder=[0.01, 0, 0])
    assert result["used_prior"]["shoulder"] is True

def test_shared_fit_downweights_hidden_landmarks_and_regularizes():
    truth = {"shoulder_elbow": 0.31, "elbow_wrist": 0.26, "hip_knee": 0.46, "knee_ankle": 0.43}
    views = [
        LandmarkView("pose-a", {k: (v, 1.0) for k, v in truth.items()}),
        LandmarkView("pose-b", {"shoulder_elbow": (0.42, 0.2), "elbow_wrist": (0.25, 1.0),
                                  "hip_knee": (0.47, 1.0), "knee_ankle": (0.42, 1.0)}),
    ]
    result = fit_shared_proportions(views, regularization=0.05)
    assert abs(result.lengths["shoulder_elbow"] - truth["shoulder_elbow"]) < 0.02
    assert abs(result.lengths["elbow_wrist"] - truth["elbow_wrist"]) < 0.02
    assert abs(result.measurements["shoulder_elbow"]["weighted_mean"] - truth["shoulder_elbow"]) < 0.02
    assert result.measurements["shoulder_elbow"]["effective_confidence"] == 1.2


def test_pose_rotation_is_reversible_and_axial_twist_is_independent():
    point = np.array([0.0, 1.0, 0.0])
    swing = rotate_point(point, axis=(0, 0, 1), radians=np.pi / 2)
    returned = rotate_point(swing, axis=(0, 0, 1), radians=-np.pi / 2)
    twisted = rotate_point(point, axis=(0, 1, 0), radians=np.pi / 2)
    assert np.allclose(returned, point, atol=1e-12)
    assert not np.allclose(twisted, swing)


def test_two_bone_solver_preserves_segment_lengths_in_supported_reach():
    root = np.array([0.0, 0.0, 0.0])
    target = np.array([0.55, 0.0, 0.2])
    elbow, wrist = solve_two_bone(root, target, 0.35, 0.3, pole=np.array([0.0, 1.0, 0.0]))
    assert np.allclose(np.linalg.norm(elbow - root), 0.35, atol=1e-10)
    assert np.allclose(np.linalg.norm(wrist - elbow), 0.3, atol=1e-10)
    assert np.allclose(wrist, target, atol=1e-10)


def test_two_bone_solver_rejects_unreachable_or_degenerate_targets():
    root = np.zeros(3)
    try:
        solve_two_bone(root, np.array([1.0, 0.0, 0.0]), 0.3, 0.2)
    except ValueError as exc:
        assert "reach" in str(exc)
    else:
        raise AssertionError("unreachable target must be rejected")


def test_landmark_schema_rejects_invalid_confidence():
    try:
        LandmarkView("bad", {"wrist": (0.2, 1.5)})
    except ValueError as exc:
        assert "confidence" in str(exc)
    else:
        raise AssertionError("invalid confidence must be rejected")
