from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.joint_lab.correctives import AngleDrivenCorrective


def test_angle_driven_corrective_is_neutral_outside_declared_range_and_smooth_inside():
    corrective = AngleDrivenCorrective(
        start_degrees=35.0,
        peak_degrees=105.0,
        end_degrees=145.0,
        displacement=np.array([[0.0, 0.0, 0.01]]),
    )
    source = np.zeros((1, 3))
    np.testing.assert_array_equal(corrective.apply(source, 20.0), source)
    np.testing.assert_array_equal(corrective.apply(source, 150.0), source)
    np.testing.assert_allclose(corrective.apply(source, 105.0), [[0.0, 0.0, 0.01]])
    assert 0.0 < corrective.weight(70.0) < 1.0
    assert 0.0 < corrective.weight(130.0) < 1.0
    assert corrective.weight(20.0) == 0.0
    assert corrective.weight(150.0) == 0.0


def test_angle_driven_corrective_rejects_invalid_ranges_and_pose_values():
    with pytest.raises(ValueError):
        AngleDrivenCorrective(90.0, 80.0, 120.0, np.zeros((1, 3)))
    corrective = AngleDrivenCorrective(35.0, 105.0, 145.0, np.zeros((1, 3)))
    with pytest.raises(ValueError):
        corrective.weight(float("nan"))
    with pytest.raises(ValueError):
        corrective.apply(np.zeros((2, 3)), 90.0)
