import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from human_assembly.registration import fit_similarity


def test_similarity_registration_uses_eye_pair_and_neck_without_reflection():
    source = {"eye_l": (1.0, 0.0, 0.0), "eye_r": (-1.0, 0.0, 0.0), "neck": (0.0, 0.0, -2.0)}
    target = {"eye_l": (-2.0, 3.0, 5.0), "eye_r": (2.0, 3.0, 5.0), "neck": (0.0, 3.0, 1.0)}
    transform = fit_similarity(source, target)
    assert transform.scale == pytest.approx(2.0)
    assert transform.reflected is False
    for name in source:
        assert transform.apply(source[name]) == pytest.approx(target[name], abs=1e-7)


def test_similarity_registration_rejects_degenerate_or_missing_landmarks():
    with pytest.raises(ValueError, match="three non-collinear"):
        fit_similarity({"a": (0, 0, 0), "b": (1, 0, 0), "c": (2, 0, 0)},
                       {"a": (0, 0, 0), "b": (1, 0, 0), "c": (2, 0, 0)})
    with pytest.raises(ValueError, match="same landmark names"):
        fit_similarity({"a": (0, 0, 0)}, {"b": (0, 0, 0)})
