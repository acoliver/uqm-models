"""Image-plane rigid arm fitting, torso-normalised landmarks and palm alignment."""
import numpy as np
import pytest

from tools.human_body import (fit_arm_to_image_plane, rotate_point, torso_plane_point,
                              twist_swing_alignment)

SHOULDERS = ([0.22, -0.02, 1.42], [-0.22, -0.02, 1.42])
HIPS = ([0.14, 0.0, 0.92], [-0.14, 0.0, 0.92])


def test_torso_plane_point_maps_normalised_landmarks_to_body_plane():
    assert torso_plane_point([0.0, 0.0], SHOULDERS, HIPS) == pytest.approx([0.0, 1.42])
    assert torso_plane_point([0.5, 0.0], SHOULDERS, HIPS) == pytest.approx([0.22, 1.42])
    assert torso_plane_point([-0.25, 1.0], SHOULDERS, HIPS) == pytest.approx([-0.11, 0.92])
    with pytest.raises(ValueError, match="width"):
        torso_plane_point([0, 0], ([0, 0, 1.4], [0, 0, 1.4]), HIPS)
    with pytest.raises(ValueError, match="height"):
        torso_plane_point([0, 0], SHOULDERS, ([0.1, 0, 1.5], [-0.1, 0, 1.5]))


def _truth():
    shoulder = np.array([0.22, -0.02, 1.42])
    elbow = shoulder + 0.31 * np.array([0.05, -0.55, -0.83]) / np.linalg.norm([0.05, -0.55, -0.83])
    wrist = elbow + 0.255 * np.array([-0.97, -0.1, 0.2]) / np.linalg.norm([-0.97, -0.1, 0.2])
    return shoulder, elbow, wrist


def test_rigid_image_plane_fit_recovers_exact_pose_with_depth_priors():
    shoulder, elbow, wrist = _truth()
    fit = fit_arm_to_image_plane(shoulder, 0.31, 0.255, elbow[[0, 2]], wrist[[0, 2]],
                                 elbow_depth=elbow[1], wrist_depth=wrist[1])
    assert fit["elbow"] == pytest.approx(elbow.tolist(), abs=1e-6)
    assert fit["wrist"] == pytest.approx(wrist.tolist(), abs=1e-6)
    assert np.linalg.norm(np.subtract(fit["elbow"], shoulder)) == pytest.approx(0.31, abs=1e-10)
    assert np.linalg.norm(np.subtract(fit["wrist"], fit["elbow"])) == pytest.approx(0.255, abs=1e-10)
    assert fit["image_residuals_m"]["wrist"] < 1e-6


def test_front_depth_side_is_chosen_without_priors():
    shoulder, elbow, wrist = _truth()
    fit = fit_arm_to_image_plane(shoulder, 0.31, 0.255, elbow[[0, 2]], wrist[[0, 2]], front="-Y")
    assert fit["elbow"][1] < shoulder[1]
    back = fit_arm_to_image_plane(shoulder, 0.31, 0.255, elbow[[0, 2]], wrist[[0, 2]], front="+Y")
    assert back["elbow"][1] > shoulder[1]


def test_unreachable_forearm_shares_error_by_confidence_and_keeps_lengths():
    shoulder = np.array([0.22, -0.02, 1.42])
    elbow_xz, wrist_xz = np.array([0.24, 1.15]), np.array([-0.075, 1.205])  # 0.32 m apart > 0.255
    low = fit_arm_to_image_plane(shoulder, 0.31, 0.255, elbow_xz, wrist_xz,
                                 elbow_confidence=0.9, wrist_confidence=0.2)
    high = fit_arm_to_image_plane(shoulder, 0.31, 0.255, elbow_xz, wrist_xz,
                                  elbow_confidence=0.9, wrist_confidence=0.9)
    for fit in (low, high):
        assert np.linalg.norm(np.subtract(fit["elbow"], shoulder)) == pytest.approx(0.31, abs=1e-10)
        assert np.linalg.norm(np.subtract(fit["wrist"], fit["elbow"])) == pytest.approx(0.255, abs=1e-10)
    assert high["image_residuals_m"]["wrist"] < low["image_residuals_m"]["wrist"]
    assert high["image_residuals_m"]["elbow"] > low["image_residuals_m"]["elbow"]
    # the elbow moves toward the crossing wrist (inward) instead of a sequential clamp
    assert high["elbow"][0] < elbow_xz[0]


def test_depth_priors_order_two_arms_and_inputs_are_validated():
    shoulder, elbow, wrist = _truth()
    front = fit_arm_to_image_plane(shoulder, 0.31, 0.255, elbow[[0, 2]], wrist[[0, 2]],
                                   elbow_depth=-0.17, wrist_depth=-0.26, depth_weight=1.0)
    back = fit_arm_to_image_plane(shoulder, 0.31, 0.255, elbow[[0, 2]], wrist[[0, 2]],
                                  elbow_depth=-0.13, wrist_depth=-0.16, depth_weight=1.0)
    assert front["wrist"][1] < back["wrist"][1] - 0.04
    with pytest.raises(ValueError, match="length"):
        fit_arm_to_image_plane(shoulder, 0.0, 0.255, elbow[[0, 2]], wrist[[0, 2]])
    with pytest.raises(ValueError, match="confidence"):
        fit_arm_to_image_plane(shoulder, 0.31, 0.255, elbow[[0, 2]], wrist[[0, 2]], wrist_confidence=2)
    with pytest.raises(ValueError, match="finite"):
        fit_arm_to_image_plane(shoulder, 0.31, 0.255, [np.nan, 1.0], wrist[[0, 2]])


def test_twist_then_swing_alignment_reproduces_target_and_respects_limits():
    axis = np.array([0.0, 1.0, 0.0])
    normal = np.array([0.0, 0.0, 1.0])
    target = np.array([1.0, 0.0, 0.0])
    pure = twist_swing_alignment(normal, target, axis)
    assert pure["twist"] == pytest.approx(np.pi / 2)
    assert pure["swing"] == pytest.approx(0.0, abs=1e-9)
    assert pure["residual_rad"] == pytest.approx(0.0, abs=1e-9)
    mixed_target = np.array([0.6, 0.6, 0.0]) / np.linalg.norm([0.6, 0.6, 0.0])
    mixed = twist_swing_alignment(normal, mixed_target, axis)
    assert mixed["residual_rad"] == pytest.approx(0.0, abs=1e-9)
    assert abs(np.dot(mixed["swing_axis"], axis)) < 1e-9
    rebuilt = rotate_point(rotate_point(normal, axis, mixed["twist"]), mixed["swing_axis"], mixed["swing"])
    assert rebuilt == pytest.approx(mixed["aligned_normal"], abs=1e-9)
    assert rebuilt == pytest.approx(mixed_target, abs=1e-9)
    limited = twist_swing_alignment(normal, target, axis, twist_limits=(-0.5, 0.5), swing_limit=0.4)
    assert limited["twist"] == pytest.approx(0.5)
    assert abs(limited["swing"]) <= 0.4 + 1e-12
    assert abs(np.dot(limited["swing_axis"], axis)) < 1e-9
    assert 0 < limited["residual_rad"] < np.pi / 2
    with pytest.raises(ValueError, match="nonzero"):
        twist_swing_alignment([0, 0, 0], target, axis)


def _segment_distance(p, a, b):
    p, a, b = map(np.asarray, (p, a, b))
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return float(np.linalg.norm(p - (a + t * (b - a))))


def test_swing_lands_point_on_segment_surface_with_minimal_bounded_rotation():
    from tools.human_body import swing_point_to_segment_surface

    pivot = np.array([-0.09, -0.20, 1.22])
    palm = np.array([-0.175, -0.22, 1.24])          # palm centre floating 0.10 m from the arm axis
    head, tail = np.array([-0.21, -0.02, 1.42]), np.array([-0.21, -0.16, 1.15])
    result = swing_point_to_segment_surface(pivot, palm, head, tail, standoff=0.06, swing_limit=1.0)
    moved = np.asarray(result["point"])
    assert np.linalg.norm(moved - pivot) == pytest.approx(np.linalg.norm(palm - pivot), abs=1e-9)
    assert _segment_distance(moved, head, tail) == pytest.approx(0.06, abs=2e-3)
    assert 0 < result["angle"] <= 1.0 + 1e-9
    assert rotate_point(palm - pivot, result["axis"], result["angle"]) + pivot == pytest.approx(moved, abs=1e-9)
    # already on the surface: no rotation
    still = swing_point_to_segment_surface(pivot, moved, head, tail, standoff=0.06, swing_limit=1.0)
    assert still["angle"] < 0.03
    # an unreachable surface within the limit returns the best bounded swing and reports the gap
    bounded = swing_point_to_segment_surface(pivot, palm, head, tail, standoff=0.06, swing_limit=0.05)
    assert bounded["angle"] <= 0.05 + 1e-9
    assert bounded["surface_error_m"] > 0.005
    with pytest.raises(ValueError, match="standoff"):
        swing_point_to_segment_surface(pivot, palm, head, tail, standoff=-0.1, swing_limit=1.0)


def test_contact_capsule_term_brings_extended_forearm_point_onto_target_limb():
    shoulder = np.array([0.218, -0.02, 1.424])
    elbow_xz, wrist_xz = np.array([0.239, 1.15]), np.array([-0.075, 1.206])
    head, tail = np.array([-0.218, -0.02, 1.424]), np.array([-0.206, -0.16, 1.148])
    free = fit_arm_to_image_plane(shoulder, 0.31, 0.255, elbow_xz, wrist_xz, elbow_confidence=0.9,
                                  wrist_confidence=0.8, elbow_depth=-0.20, wrist_depth=-0.25, depth_weight=1.0)
    contact = {"head": head, "tail": tail, "standoff": 0.065, "extension": 0.06, "weight": 50.0}
    held = fit_arm_to_image_plane(shoulder, 0.31, 0.255, elbow_xz, wrist_xz, elbow_confidence=0.9,
                                  wrist_confidence=0.8, elbow_depth=-0.20, wrist_depth=-0.25,
                                  depth_weight=1.0, contacts=[contact])
    wrist, elbow = np.asarray(held["wrist"]), np.asarray(held["elbow"])
    palm = wrist + 0.06 * (wrist - elbow) / np.linalg.norm(wrist - elbow)
    assert _segment_distance(palm, head, tail) == pytest.approx(0.065, abs=0.01)
    assert held["contact_residuals_m"][0] == pytest.approx(_segment_distance(palm, head, tail) - 0.065, abs=1e-9)
    free_wrist, free_elbow = np.asarray(free["wrist"]), np.asarray(free["elbow"])
    free_palm = free_wrist + 0.06 * (free_wrist - free_elbow) / np.linalg.norm(free_wrist - free_elbow)
    assert _segment_distance(free_palm, head, tail) > 0.08
    assert held["elbow"][0] < free["elbow"][0] - 0.02          # elbow comes inward
    assert np.linalg.norm(elbow - shoulder) == pytest.approx(0.31, abs=1e-10)
    assert np.linalg.norm(wrist - elbow) == pytest.approx(0.255, abs=1e-10)
    with pytest.raises(ValueError, match="contact"):
        fit_arm_to_image_plane(shoulder, 0.31, 0.255, elbow_xz, wrist_xz,
                               contacts=[{**contact, "standoff": -1.0}])
