import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from human_assembly.pose import shortest_quaternion, pose_schedule


def test_pose_schedule_holds_fitted_reference_pose_at_frame_19_and_releases():
    schedule = pose_schedule()
    assert schedule[1] == "neutral"
    assert schedule[17] == schedule[19] == schedule[23] == "reference"
    assert schedule[48] == "release"
    assert len(schedule) == 48


def test_shortest_quaternion_matches_sign_and_does_not_change_orientation():
    reference = (0.5, 0.5, 0.5, 0.5)
    opposite = tuple(-value for value in reference)

    result = shortest_quaternion(reference, opposite)

    assert result == pytest.approx(reference)
    assert sum(a * b for a, b in zip(reference, result)) > 0.999


def test_shortest_quaternion_rejects_zero_or_nonfinite_values():
    with pytest.raises(ValueError, match="finite non-zero"):
        shortest_quaternion((0.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="finite non-zero"):
        shortest_quaternion((float("nan"), 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
