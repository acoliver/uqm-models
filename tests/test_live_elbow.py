
from pathlib import Path
import sys

import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))




def test_native_rotation_driver_targets_local_bone_transform_not_custom_properties():
    from tools.joint_lab.live_elbow import rotation_driver_spec

    spec = rotation_driver_spec("forearm_fk.R", "ROT_X", 0.0, 125.0, 250.0)
    assert spec["variable_type"] == "TRANSFORMS"
    assert spec["transform_type"] == "ROT_X"
    assert spec["transform_space"] == "LOCAL_SPACE"
    assert spec["bone_target"] == "forearm_fk.R"
    assert spec["expression"].count("a") >= 2
    assert "max(0.0" in spec["expression"]
    assert len(spec["expression"]) < 256
    assert "live_" not in spec["expression"]
    bump = lambda degrees: eval(spec["expression"], {"a": np.deg2rad(degrees)})
    assert bump(0.0) == pytest.approx(0.0)
    assert bump(125.0) == pytest.approx(1.0)
    assert 0.0 < bump(93.0) < 1.0
    assert bump(250.0) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="symmetric support"):
        rotation_driver_spec("forearm_fk.R", "ROT_X", 0.0, 125.0, 180.0)


def test_inverse_corrective_capture_round_trips_synthetic_affine_skinning():
    from tools.joint_lab.correctives import capture_inverse_corrective

    base = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    sculpted = np.array([[0.2, -0.1, 0.0], [1.1, 0.3, -0.2]])
    transforms = np.array([
        [[1.0, 0.0, 0.0, 2.0], [0.0, 2.0, 0.0, 1.0], [0.0, 0.0, 1.0, -1.0], [0.0, 0.0, 0.0, 1.0]],
        [[0.0, -1.0, 0.0, -2.0], [1.0, 0.0, 0.0, 0.5], [0.0, 0.0, 0.5, 3.0], [0.0, 0.0, 0.0, 1.0]],
    ])
    posed = np.einsum("nij,nj->ni", transforms[:, :3, :3], sculpted) + transforms[:, :3, 3]

    delta = capture_inverse_corrective(base, posed, transforms)

    np.testing.assert_allclose(base + delta, sculpted, atol=1e-10)


def test_inverse_corrective_capture_rejects_singular_and_ill_conditioned_skinning():
    from tools.joint_lab.correctives import capture_inverse_corrective

    base = np.zeros((1, 3))
    posed = np.ones((1, 3))
    singular = np.eye(4)[None, ...]
    singular[0, 2, 2] = 0.0
    with pytest.raises(ValueError, match="singular or ill-conditioned"):
        capture_inverse_corrective(base, posed, singular)
    ill_conditioned = np.eye(4)[None, ...]
    ill_conditioned[0, 2, 2] = 1e-12
    with pytest.raises(ValueError, match="singular or ill-conditioned"):
        capture_inverse_corrective(base, posed, ill_conditioned, condition_limit=1e8)
