"""Quaternion helpers (w, x, y, z) and Blender-compatible 'XYZ' Euler conversion, in numpy.

Blender's XYZ Euler applies X first: R = Rz(z) @ Ry(y) @ Rx(x). These functions run both in the venv (tests,
planning) and inside Blender's Python, so they use numpy only.
"""
from __future__ import annotations

import math

import numpy as np

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def normalize(q) -> np.ndarray:
    q = np.asarray(q, float)
    return q / np.linalg.norm(q)


def quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_conj(q) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], float)


def quat_from_axis_angle(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([[math.cos(angle / 2)], axis * math.sin(angle / 2)])


def rotate(q, v) -> np.ndarray:
    return quat_to_matrix(q) @ np.asarray(v, float)


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = normalize(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_from_matrix(m) -> np.ndarray:
    m = np.asarray(m, float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = normalize(q)
    return q if q[0] >= 0 else -q


def quat_from_euler_xyz(e) -> np.ndarray:
    qx = quat_from_axis_angle((1, 0, 0), e[0])
    qy = quat_from_axis_angle((0, 1, 0), e[1])
    qz = quat_from_axis_angle((0, 0, 1), e[2])
    return quat_mul(qz, quat_mul(qy, qx))


def _wrap_to(a: float, ref: float) -> float:
    return a + 2 * math.pi * round((ref - a) / (2 * math.pi))


def euler_xyz_from_quat(q, compat=None) -> tuple:
    """Euler XYZ for q. With `compat`, choose the solution branch and 2*pi offsets nearest to it (like Blender's
    compatible conversion), so consecutive keys never interpolate the long way round."""
    m = quat_to_matrix(q)
    cy = math.hypot(m[0, 0], m[1, 0])
    if cy > 16 * np.finfo(float).eps:
        e1 = (math.atan2(m[2, 1], m[2, 2]), math.atan2(-m[2, 0], cy), math.atan2(m[1, 0], m[0, 0]))
        e2 = (math.atan2(-m[2, 1], -m[2, 2]), math.atan2(-m[2, 0], -cy), math.atan2(-m[1, 0], -m[0, 0]))
        sols = [e1, e2]
    else:
        sols = [(math.atan2(-m[1, 2], m[1, 1]), math.atan2(-m[2, 0], cy), 0.0)]
    if compat is None:
        return min(sols, key=lambda e: sum(abs(a) for a in e))
    adjusted = [tuple(_wrap_to(a, c) for a, c in zip(e, compat)) for e in sols]
    return min(adjusted, key=lambda e: sum(abs(a - c) for a, c in zip(e, compat)))


def quat_angle(a, b) -> float:
    """Rotation angle (radians, 0..pi) between two orientations, independent of quaternion sign."""
    d = abs(float(np.dot(normalize(a), normalize(b))))
    return 2 * math.acos(min(1.0, d))


def slerp(a, b, t: float) -> np.ndarray:
    """Shortest-arc spherical interpolation."""
    a, b = normalize(a), normalize(b)
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9999995:
        return normalize(a + (b - a) * t)
    th = math.acos(min(1.0, d))
    s = math.sin(th)
    return (math.sin((1 - t) * th) / s) * a + (math.sin(t * th) / s) * b


def swing_twist(q, axis):
    """Split q = swing * twist, twist about `axis` (in q's local frame)."""
    q = normalize(q)
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    p = axis * float(np.dot(q[1:], axis))
    twist = np.concatenate([[q[0]], p])
    n = np.linalg.norm(twist)
    twist = IDENTITY.copy() if n < 1e-12 else twist / n
    swing = quat_mul(q, quat_conj(twist))
    return swing, twist


def twist_angle(q, axis) -> float:
    """Signed twist about `axis`, in (-pi, pi]."""
    _, t = swing_twist(q, axis)
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    ang = 2 * math.atan2(float(np.dot(t[1:], axis)), t[0])
    return (ang + math.pi) % (2 * math.pi) - math.pi


def arc_deviation(q, a, b, samples: int = 512) -> float:
    """Smallest rotation angle from q to the shortest slerp path between a and b (radians)."""
    return min(quat_angle(q, slerp(a, b, t)) for t in np.linspace(0.0, 1.0, samples))


def premultiply_world(basis, rest_rot, world_q) -> np.ndarray:
    """Basis rotation that adds an armature-space rotation `world_q` about the bone head, for a bone whose
    parents are unposed: rest @ new = world @ rest @ basis."""
    rest_q = quat_from_matrix(rest_rot)
    local = quat_mul(quat_conj(rest_q), quat_mul(world_q, rest_q))
    return normalize(quat_mul(local, basis))
