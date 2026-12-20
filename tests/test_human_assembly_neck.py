import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from human_assembly.neck import align_cyclic_contours, blend_vertex_weights, correspondence_gaps
from human_assembly.neck import sample_cyclic_contour, smooth_transition
from human_assembly.neck import is_head_remnant_face, zipper_triangles


def test_smooth_transition_has_zero_slope_and_exact_endpoints():
    assert smooth_transition(0.0) == 0.0
    assert smooth_transition(1.0) == 1.0
    assert smooth_transition(0.5) == pytest.approx(0.5)
    assert smooth_transition(1e-5) < 1e-8
    assert 1.0 - smooth_transition(1.0 - 1e-5) < 1e-8


def test_blend_vertex_weights_preserves_bone_influences_and_normalizes():
    body = {"spine": 0.7, "neck": 0.3}
    face = {"head": 1.0}
    assert blend_vertex_weights(body, face, 0.0) == pytest.approx(body)
    assert blend_vertex_weights(body, face, 1.0) == pytest.approx(face)
    middle = blend_vertex_weights(body, face, 0.5)
    assert middle == pytest.approx({"spine": 0.35, "neck": 0.15, "head": 0.5})
    assert sum(middle.values()) == pytest.approx(1.0)


def test_blend_vertex_weights_rejects_invalid_weights_and_fraction():
    with pytest.raises(ValueError, match="finite non-negative"):
        blend_vertex_weights({"spine": -0.1}, {"head": 1.0}, 0.5)
    with pytest.raises(ValueError, match="between zero and one"):
        blend_vertex_weights({"spine": 1.0}, {"head": 1.0}, 1.1)


def test_boundary_gap_uses_exact_source_to_bridge_vertex_correspondence():
    source = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0354489)]
    bridge = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0354489)]
    assert correspondence_gaps(source, bridge, [1], [1]) == pytest.approx([0.0])
    # A nearest-any-vertex comparison would falsely report zero for this
    # incorrect source correspondence, which is why indices are contractual.
    assert correspondence_gaps(source, bridge, [1], [0]) == pytest.approx([0.0354489])


def test_boundary_gap_requires_complete_valid_correspondence():
    with pytest.raises(ValueError, match="same number"):
        correspondence_gaps([(0, 0, 0)], [(0, 0, 0)], [0], [])
    with pytest.raises(IndexError, match="outside"):
        correspondence_gaps([(0, 0, 0)], [(0, 0, 0)], [1], [0])


def test_head_remnant_detection_uses_head_groups_and_spatial_region_not_height_alone():
    head_face = {"head": 0.8, "scalp": 0.2}
    head_vertices = [(0.0, 0.0, 1.58), (0.03, 0.0, 1.70), (0.0, 0.03, 1.69)]
    raised_hand = {"hand_l": 0.8, "lowerarm_l": 0.2}
    hand_vertices = [(0.45, 0.0, 1.62), (0.5, 0.0, 1.68), (0.46, 0.03, 1.66)]

    assert is_head_remnant_face(head_face, head_vertices, (0.0, 0.0, 1.577812), 1.577812, 0.18)
    assert not is_head_remnant_face(raised_hand, hand_vertices, (0.0, 0.0, 1.577812), 1.577812, 0.18)
    assert not is_head_remnant_face({"spine_03": 1.0}, head_vertices,
                                    (0.0, 0.0, 1.577812), 1.577812, 0.18)


def test_head_remnant_face_keeps_below_plane_crossings_for_exact_bisect():
    crossing_head_face = {"head": 0.8, "neck_01": 0.2}
    points = [(-0.03, 0.0, 1.54), (0.03, 0.0, 1.54), (0.0, 0.02, 1.61)]
    assert not is_head_remnant_face(crossing_head_face, points, (0, 0, 1.5778), 1.5778, 0.18)


def test_head_remnant_detection_includes_hidden_head_helpers_but_keeps_neck_below_trim():
    helper_hair = {"head": 0.4, "helper-hair": 0.6}
    helper_vertices = [(0.02, 0.0, 1.60), (0.04, 0.0, 1.66), (0.0, 0.02, 1.64)]
    below_trim = [(0.02, 0.0, 1.54), (0.04, 0.0, 1.56), (0.0, 0.02, 1.55)]

    assert is_head_remnant_face(helper_hair, helper_vertices, (0.0, 0.0, 1.577812), 1.577812, 0.18)
    assert not is_head_remnant_face(helper_hair, below_trim, (0.0, 0.0, 1.577812), 1.577812, 0.18)


def test_align_cyclic_contours_resolves_winding_and_start_by_arc_length():
    reference = [(math.cos(i * math.tau / 8), math.sin(i * math.tau / 8), 0.0) for i in range(8)]
    donor = list(reversed(reference[3:] + reference[:3]))

    aligned = align_cyclic_contours(reference, donor)

    assert aligned == reference


def test_zipper_triangles_covers_unequal_cyclic_contours_without_dropping_vertices():
    triangles = zipper_triangles([0, 1, 2, 3], [4, 5, 6, 7, 8, 9])

    assert len(triangles) == 10
    assert all(len(set(face)) == 3 for face in triangles)
    assert {index for face in triangles for index in face} == set(range(10))
    assert all(len(face) == 3 for face in triangles)



def test_head_remnant_detection_removes_neck_centred_head_joint_helpers():
    helper_weights = {"joint-head": 1.0, "JointCubes": 1.0, "neck_01": 1.0}
    helper_vertices = [(0.0, 0.0, 1.60), (0.01, 0.0, 1.63), (0.0, 0.01, 1.62)]
    assert is_head_remnant_face(helper_weights, helper_vertices, (0.0, 0.0, 1.577812), 1.577812, 0.18)




def test_head_remnant_detection_catches_low_weight_generic_head_near_trim():
    neck_head_weights = {"head": 0.19, "neck_01": 0.68, "spine_03": 0.11}
    neck_vertices = [(-0.03, -0.01, 1.5965), (0.03, -0.01, 1.5965), (0.0, 0.02, 1.589)]
    assert is_head_remnant_face(neck_head_weights, neck_vertices, (0.0, 0.0, 1.577812), 1.577812, 0.18)


def test_zipper_triangles_rejects_invalid_contours():
    with pytest.raises(ValueError, match="at least three"):
        zipper_triangles([0, 1], [2, 3, 4])
    with pytest.raises(ValueError, match="unique"):
        zipper_triangles([0, 1, 1], [2, 3, 4])


def test_zipper_triangles_uses_contour_arc_parameters_for_advancement():
    triangles = zipper_triangles(
        [0, 1, 2, 3], [4, 5, 6, 7],
        first_parameters=[0.0, 0.1, 0.4, 0.8],
        second_parameters=[0.0, 0.3, 0.5, 0.7],
    )

    assert triangles[0] == (0, 1, 4)

def test_sample_cyclic_contour_interpolates_segments_and_wraps_at_one():
    points = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 2.0, 0.0), (0.0, 2.0, 0.0)]
    parameters = [0.0, 0.25, 0.5, 0.75]
    assert sample_cyclic_contour(points, parameters, 0.125) == pytest.approx((1.0, 0.0, 0.0))
    assert sample_cyclic_contour(points, parameters, 1.0) == pytest.approx(points[0])
