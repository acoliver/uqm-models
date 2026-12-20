import numpy as np
import pytest

from tools.human_body import solve_arm_observations


def test_manual_occluded_landmarks_and_front_depth_prior_make_a_plausible_fold():
    result = solve_arm_observations(
        shoulder=[0.22, -0.04, 1.42],
        observations={
            "elbow": {"point": [0.30, None, 1.25], "confidence": 0.9},
            "wrist": {"point": [0.05, None, 1.31], "confidence": 0.2},
        },
        upper_length=0.31,
        forearm_length=0.255,
        rest_elbow=[0.40, 0.0, 1.19],
        rest_wrist=[0.51, 0.0, 1.06],
        front="-Y",
        near_camera_depth=-0.20,
        arm_depth_offset=-0.035,
    )
    elbow, wrist = np.asarray(result["elbow"]), np.asarray(result["wrist"])
    shoulder = np.asarray(result["shoulder"])
    assert np.linalg.norm(elbow - shoulder) == pytest.approx(0.31, abs=1e-8)
    assert np.linalg.norm(wrist - elbow) == pytest.approx(0.255, abs=1e-8)
    assert wrist[1] < -0.20
    assert result["used_manual_observation"]["elbow"] is True
    assert result["used_manual_observation"]["wrist"] is True
    assert result["depth_prior"]["front_axis"] == "-Y"


def test_opposed_arm_depth_layers_are_separate_and_config_validation_is_strict():
    common = dict(shoulder=[0.2, -0.03, 1.4],
                  observations={"wrist": {"point": [0.02, None, 1.3], "confidence": 0.1}},
                  upper_length=0.31, forearm_length=0.255,
                  rest_elbow=[0.4, 0.0, 1.2], rest_wrist=[0.5, 0.0, 1.05],
                  near_camera_depth=-0.18)
    front = solve_arm_observations(**common, arm_depth_offset=-0.03)
    back = solve_arm_observations(**common, arm_depth_offset=0.03)
    assert front["wrist"][1] < back["wrist"][1]
    assert np.linalg.norm(np.asarray(front["elbow"]) - common["shoulder"]) == pytest.approx(0.31)
    with pytest.raises(ValueError, match="point"):
        solve_arm_observations(**{**common, "observations": {"wrist": {"point": [0.0], "confidence": 0.1}}},
                               arm_depth_offset=-0.03)
