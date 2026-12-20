"""Quaternion/Euler helpers used to key FK motion along shortest rotations in the rig's XYZ Euler schema."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from human_motion import rotations as r  # noqa: E402


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@pytest.mark.parametrize("e", [(0.0, 0.0, 0.0), (0.58, 0.2, -0.65), (0.33, 0.22, -1.16), (0.24, 0.07, 1.53),
                               (-1.2, 0.9, 2.8)])
def test_euler_xyz_matches_blender_convention_and_round_trips(e):
    q = r.quat_from_euler_xyz(e)
    expect = _rz(e[2]) @ _ry(e[1]) @ _rx(e[0])  # Blender 'XYZ': X applied first
    assert np.allclose(r.quat_to_matrix(q), expect, atol=1e-12)
    back = r.euler_xyz_from_quat(q, compat=e)
    assert np.allclose(back, e, atol=1e-9)
    assert r.quat_angle(r.quat_from_matrix(expect), q) < 1e-7


def test_compatible_euler_stays_on_the_previous_branch():
    prev = (0.1, 0.2, 3.1)
    q = r.quat_from_euler_xyz((0.1, 0.2, 3.1 + 0.1))  # z crosses +pi
    e = r.euler_xyz_from_quat(q, compat=prev)
    assert abs(e[2] - 3.2) < 1e-9
    assert np.allclose(r.quat_to_matrix(r.quat_from_euler_xyz(e)), r.quat_to_matrix(q), atol=1e-12)


def test_slerp_takes_the_shortest_path_even_with_opposite_sign_inputs():
    a = r.quat_from_axis_angle((0, 0, 1), 0.0)
    b = -r.quat_from_axis_angle((0, 0, 1), math.radians(60))  # same rotation, far hemisphere
    mid = r.slerp(a, b, 0.5)
    assert math.isclose(math.degrees(r.quat_angle(a, mid)), 30.0, abs_tol=1e-9)
    assert math.isclose(math.degrees(r.quat_angle(mid, b)), 30.0, abs_tol=1e-9)
    assert np.allclose(r.slerp(a, b, 0.0), a) and r.quat_angle(r.slerp(a, b, 1.0), b) < 1e-9


def test_swing_twist_recomposes_and_isolates_the_axis_component():
    axis = np.array([0.0, 1.0, 0.0])
    twist = r.quat_from_axis_angle(axis, 0.7)
    swing = r.quat_from_axis_angle((1, 0, 0.2), 1.1)
    q = r.quat_mul(swing, twist)
    s, t = r.swing_twist(q, axis)
    assert r.quat_angle(r.quat_mul(s, t), q) < 1e-9
    assert math.isclose(r.twist_angle(q, axis), 0.7, abs_tol=1e-9)
    assert abs(r.rotate(s, axis) @ axis) < 1.0  # the swing moves the axis
    assert abs(r.twist_angle(s, axis)) < 1e-9


def test_arc_deviation_is_zero_on_the_slerp_path_and_positive_off_it():
    a = r.quat_from_axis_angle((0, 0, 1), 0.0)
    b = r.quat_from_axis_angle((0, 0, 1), 1.2)
    assert r.arc_deviation(r.slerp(a, b, 0.37), a, b) < 1e-3
    off = r.quat_mul(r.quat_from_axis_angle((1, 0, 0), math.radians(10)), r.slerp(a, b, 0.5))
    assert 9.0 < math.degrees(r.arc_deviation(off, a, b)) < 10.5


def test_rotation_about_a_world_axis_converts_to_bone_local_basis():
    rest = _rz(0.4) @ _rx(0.9)  # armature-space rest rotation of an unparented-pose bone
    basis = r.quat_from_euler_xyz((0.2, -0.1, 0.3))
    world = r.quat_from_axis_angle((1, 0, 0), -0.5)
    new = r.premultiply_world(basis, rest, world)
    assert np.allclose(rest @ r.quat_to_matrix(new), r.quat_to_matrix(world) @ rest @ r.quat_to_matrix(basis),
                       atol=1e-12)
