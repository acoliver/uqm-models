import json
import sys
from pathlib import Path

import numpy as np

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from human_face.cli import read_observations
from human_face.build import read_manifest


def test_manual_landmark_json_preserves_confidence_visibility_and_camera(tmp_path):
    source = tmp_path / "manual.json"
    source.write_text(json.dumps({"views": [{"name": "front", "vertex_ids": [1, 4],
        "pixels": [[12, 20], [18, 27]], "confidence": [0.9, 0.2], "visible": [True, False],
        "yaw": 0.1, "scale": 200.0, "translation": [50, 40]}]}))
    observation = read_observations(source)[0]
    ids, pixels, confidence = observation.arrays()
    assert ids.tolist() == [1]
    assert pixels.tolist() == [[12.0, 20.0]]
    assert confidence.tolist() == [0.9]
    assert observation.yaw == 0.1
    assert observation.translation == (50, 40)


def test_manual_landmark_json_defaults_to_all_visible_and_unit_confidence(tmp_path):
    source = tmp_path / "manual.json"
    source.write_text(json.dumps({"views": [{"vertex_ids": [0], "pixels": [[0, 0]]}]}))
    ids, _, confidence = read_observations(source)[0].arrays()
    assert ids.tolist() == [0]
    assert np.array_equal(confidence, np.ones(1))


def test_build_manifest_resolves_real_front_and_optional_profile_relative_to_manifest(tmp_path):
    manifest = tmp_path / "views.json"
    manifest.write_text(json.dumps({"front": {"image": "portrait.png", "yaw": 0.0},
                                    "side": {"image": "side.png", "yaw": 1.57, "inferred": True}}))
    data, references = read_manifest(manifest)
    assert data["front"]["yaw"] == 0.0
    assert references == {"front": tmp_path / "portrait.png", "side": tmp_path / "side.png"}


def test_build_manifest_requires_a_front_image(tmp_path):
    manifest = tmp_path / "views.json"
    manifest.write_text(json.dumps({"side": {"image": "side.png"}}))
    with pytest.raises(ValueError, match="front.image"):
        read_manifest(manifest)
