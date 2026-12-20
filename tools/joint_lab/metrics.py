"""Geometry measurements with explicit definitions for joint-lab reports."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CrossSection:
    area: float
    depth: float
    width: float
    point_count: int


def wrist_drift(rest_center: np.ndarray, posed_center: np.ndarray) -> float:
    """Euclidean displacement of a tracked wrist center, in scene units."""
    rest_center = np.asarray(rest_center, dtype=float)
    posed_center = np.asarray(posed_center, dtype=float)
    if rest_center.shape != (3,) or posed_center.shape != (3,):
        raise ValueError("wrist centers must be 3D vectors")
    return float(np.linalg.norm(posed_center - rest_center))


def cross_section(points: np.ndarray, center: np.ndarray, axis: np.ndarray,
                  frame_u: np.ndarray, frame_v: np.ndarray) -> CrossSection:
    """Approximate section from sampled limb points projected into a local plane.

    The reported area is the area of the 2D convex hull (shoelace formula),
    depth/width are full projected extents. Inputs and outputs use scene units.
    """
    points = np.asarray(points, dtype=float)
    center = np.asarray(center, dtype=float)
    axis = _unit(axis)
    u, v = _unit(frame_u), _unit(frame_v)
    if points.ndim != 2 or points.shape[1] != 3 or center.shape != (3,):
        raise ValueError("points must be Nx3 and center a 3D vector")
    if abs(np.dot(axis, u)) > 1e-5 or abs(np.dot(axis, v)) > 1e-5 or abs(np.dot(u, v)) > 1e-5:
        raise ValueError("axis and local section frame must be orthogonal")
    xy = np.column_stack(((points - center) @ u, (points - center) @ v))
    if len(xy) < 3:
        return CrossSection(0.0, float(np.ptp(xy[:, 0])) if len(xy) else 0.0,
                            float(np.ptp(xy[:, 1])) if len(xy) else 0.0, len(xy))
    hull = _convex_hull(xy)
    area = 0.5 * abs(np.dot(hull[:, 0], np.roll(hull[:, 1], -1)) -
                     np.dot(hull[:, 1], np.roll(hull[:, 0], -1)))
    return CrossSection(float(area), float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])), len(points))


def edge_stretch(rest_vertices: np.ndarray, posed_vertices: np.ndarray,
                 edges: np.ndarray) -> np.ndarray:
    """Per-edge posed/rest length ratio; zero-length rest edges are rejected."""
    rest = np.asarray(rest_vertices, dtype=float)
    posed = np.asarray(posed_vertices, dtype=float)
    edges = np.asarray(edges, dtype=np.int64)
    if rest.shape != posed.shape or rest.ndim != 2 or rest.shape[1] != 3:
        raise ValueError("rest and posed vertices must have matching Nx3 shapes")
    if edges.ndim != 2 or edges.shape[1] != 2 or np.any(edges < 0) or np.any(edges >= len(rest)):
        raise ValueError("edges must be valid vertex-index pairs")
    rest_length = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    if np.any(rest_length <= np.finfo(float).eps):
        raise ValueError("rest edges must have positive length")
    posed_length = np.linalg.norm(posed[edges[:, 0]] - posed[edges[:, 1]], axis=1)
    return posed_length / rest_length


def local_crease_angles(vertices: np.ndarray, faces, center: np.ndarray,
                        radius: float) -> np.ndarray:
    """Return manifold dihedral angles for edges near a joint center, in degrees.

    Face normals use Newell's method. Only edges shared by exactly two
    nondegenerate faces with their midpoint within ``radius`` are included.
    The result is a geometric crease proxy, not a curvature estimator.
    """
    vertices = np.asarray(vertices, dtype=float)
    center = np.asarray(center, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or center.shape != (3,):
        raise ValueError("vertices must be Nx3 and center a 3D vector")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    normals = []
    edge_faces = {}
    for face_index, face in enumerate(faces):
        indices = tuple(map(int, face))
        if len(indices) < 3 or min(indices) < 0 or max(indices) >= len(vertices):
            raise ValueError("faces must contain at least three valid vertex indices")
        points = vertices[list(indices)]
        normal = np.zeros(3)
        for a, b in zip(points, np.roll(points, -1, axis=0)):
            normal += ((a[1] - b[1]) * (a[2] + b[2]),
                       (a[2] - b[2]) * (a[0] + b[0]),
                       (a[0] - b[0]) * (a[1] + b[1]))
        magnitude = float(np.linalg.norm(normal))
        normals.append(normal / magnitude if magnitude > np.finfo(float).eps else None)
        for a, b in zip(indices, indices[1:] + indices[:1]):
            edge_faces.setdefault(tuple(sorted((a, b))), []).append(face_index)

    angles = []
    for (a, b), adjacent in sorted(edge_faces.items()):
        if len(adjacent) != 2 or normals[adjacent[0]] is None or normals[adjacent[1]] is None:
            continue
        midpoint = (vertices[a] + vertices[b]) * 0.5
        if np.linalg.norm(midpoint - center) > radius:
            continue
        cosine = float(np.clip(np.dot(normals[adjacent[0]], normals[adjacent[1]]), -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cosine))))
    return np.asarray(angles, dtype=float)


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError("frame axes must be finite 3D vectors")
    length = float(np.linalg.norm(vector))
    if length <= np.finfo(float).eps:
        raise ValueError("frame axes must be nonzero")
    return vector / length


def _convex_hull(points):
    points = sorted(set(map(tuple, points.tolist())))
    if len(points) < 3:
        return np.asarray(points, dtype=float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for point in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=float)
