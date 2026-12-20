from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.joint_lab.correctives import PoseCorrective
from tools.joint_lab.metrics import cross_section, edge_stretch, local_crease_angles, wrist_drift


def test_pose_corrective_is_exact_at_target_and_releases_by_pose_distance():
    correction = PoseCorrective(
        target=np.array([90.0, 0.0]),
        displacement=np.array([[0.0, 0.0, 0.01]]),
        radii=np.array([30.0, 45.0]),
    )

    assert correction.weight(np.array([90.0, 0.0])) == pytest.approx(1.0)
    assert correction.weight(np.array([0.0, 0.0])) < 0.02
    assert correction.apply(np.array([[0.0, 0.0, 0.0]]), np.array([90.0, 0.0]))[0, 2] == pytest.approx(0.01)
    released = correction.apply(np.array([[0.0, 0.0, 0.0]]), np.array([0.0, 0.0]))[0, 2]
    assert released == pytest.approx(correction.weight(np.array([0.0, 0.0])) * 0.01)


def test_pose_corrective_weight_is_monotonic_and_does_not_mutate_inputs():
    target = np.array([0.0, 10.0])
    displacement = np.array([[0.0, 0.0, 0.02]])
    correction = PoseCorrective(target, displacement, np.array([20.0, 30.0]))
    source = np.array([[1.0, 2.0, 3.0]])
    result = correction.apply(source, np.array([0.0, 10.0]))

    assert correction.weight(np.array([10.0, 10.0])) < correction.weight(target)
    np.testing.assert_array_equal(source, [[1.0, 2.0, 3.0]])
    np.testing.assert_array_equal(displacement, [[0.0, 0.0, 0.02]])
    np.testing.assert_allclose(result, [[1.0, 2.0, 3.02]])


def test_pose_corrective_rejects_incompatible_shapes_and_nonpositive_radii():
    with pytest.raises(ValueError):
        PoseCorrective(np.zeros(2), np.zeros((3, 3)), np.ones(1))
    with pytest.raises(ValueError):
        PoseCorrective(np.zeros(2), np.zeros((3, 3)), np.array([1.0, 0.0]))


def test_metrics_use_explicit_local_frame_and_report_wrist_drift():
    points = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=float)
    section = cross_section(points, center=np.zeros(3), axis=np.array([0, 0, 1]),
                            frame_u=np.array([1, 0, 0]), frame_v=np.array([0, 1, 0]))
    assert section.area == pytest.approx(2.0)
    assert section.depth == pytest.approx(2.0)
    assert wrist_drift(np.array([0, 0, 0]), np.array([3, 4, 0])) == pytest.approx(5.0)


def test_edge_stretch_is_length_ratio_against_rest_edges():
    rest = np.array([[0., 0., 0.], [2., 0., 0.]])
    posed = np.array([[0., 0., 0.], [3., 0., 0.]])
    assert edge_stretch(rest, posed, np.array([[0, 1]])) == pytest.approx(np.array([1.5]))


def test_local_crease_reports_dihedral_angle_only_near_joint_center():
    vertices = np.array([[0, 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)
    faces = [(0, 1, 2), (0, 1, 3)]
    angles = local_crease_angles(vertices, faces, center=np.array([0, 0, 0.5]), radius=0.2)
    assert angles.tolist() == pytest.approx([90.0])
    assert local_crease_angles(vertices, faces, center=np.array([3, 3, 3]), radius=0.2).size == 0
