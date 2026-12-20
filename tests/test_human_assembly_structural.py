import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from human_assembly.neck import (
    clip_shape_keys_at_plane,
    edge_length_bounds,
    filter_visible_faces,
    require_anchor_residuals,
    require_edge_length_bound,
    require_reasonable_scale,
)


def test_anchor_residuals_enforce_registered_landmark_bound():
    with pytest.raises(ValueError, match="landmark residual"):
        require_anchor_residuals({"eye_l": 0.013, "eye_r": 0.004, "neck": 0.002}, 0.012)
    assert require_anchor_residuals({"eye_l": 0.0073, "eye_r": 0.0072, "neck": 0.0021}, 0.012)


def test_visible_face_filter_uses_actual_skin_group_without_revealing_helpers():
    faces = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
    groups = [
        {"body": 1.0}, {"body": 1.0}, {"body": 0.9},
        {"helper-hair": 1.0}, {"helper-hair": 1.0}, {"helper-hair": 1.0},
        {"body": 1.0, "joint-head": 1.0}, {"body": 1.0, "joint-head": 1.0},
        {"body": 1.0, "joint-head": 1.0},
    ]
    assert filter_visible_faces(faces, groups, "body", 0.5) == [(0, 1, 2)]


def test_shape_key_clip_cuts_bib_at_evaluated_plane_with_consistent_topology():
    basis = [(0, 0, -1), (1, 0, 1), (0, 1, 1), (0, 0, 2)]
    keys = {
        "Basis": basis,
        "jawOpen": [(0, 0, -1.1), (1, 0, 1.1), (0, 1, 1), (0, 0, 2)],
    }
    polygons = [(0, 1, 2), (1, 3, 2)]

    clipped, faces = clip_shape_keys_at_plane(keys, polygons, axis=2, value=0.0)

    assert set(clipped) == set(keys)
    assert len(clipped["Basis"]) == len(clipped["jawOpen"])
    assert all(point[2] >= -1e-9 for point in clipped["Basis"])
    assert all(point[2] >= -1e-9 for point in clipped["jawOpen"])
    assert len(faces) == 2
    assert all(len(face) >= 3 for face in faces)
    assert all(index < len(clipped["Basis"]) for face in faces for index in face)
    assert any(point[2] == pytest.approx(0.0) for point in clipped["Basis"])
    assert any(point[2] == pytest.approx(0.0) for point in clipped["jawOpen"])


def test_bridge_edge_lengths_reject_chest_length_ribbons():
    vertices = [(0, 0, 0), (0, 0, 0.02), (0, 0, 0.45)]
    minimum, maximum = edge_length_bounds(vertices, [(0, 1), (1, 2)])
    assert minimum == pytest.approx(0.02)
    assert maximum == pytest.approx(0.43)
    with pytest.raises(ValueError, match="exceeds bound"):
        require_edge_length_bound(vertices, [(0, 1), (1, 2)], 0.08)


def test_head_registration_rejects_implausible_scale():
    with pytest.raises(ValueError, match="scale"):
        require_reasonable_scale(0.2, minimum=0.65, maximum=1.45)
    assert require_reasonable_scale(0.9, minimum=0.65, maximum=1.45) == pytest.approx(0.9)
