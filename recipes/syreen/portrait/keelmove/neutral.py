"""Skull-local, UV-registered default lip-corner correction and optional smirk."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation


_LEFT_CORNER = np.asarray((641.0, 744.0))
_RIGHT_CORNER = np.asarray((905.0, 709.0))
_CORNER_RADII = np.asarray((28.0, 22.0))
_MARGIN = 0.15
_SHAPE_CENTER = np.asarray((821.0, 730.0))
_SHAPE_RADII = np.asarray((138.0, 102.0))
_SHAPE_DEPTH = 2.2
_SHAPE_LIMIT = 1.0


def _smoothstep(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _corner_height(vertices: np.ndarray, uv: np.ndarray, target: np.ndarray) -> float:
    distance = np.linalg.norm((uv - target) / _CORNER_RADII, axis=1)
    selected = distance < 0.28
    if not np.any(selected):
        selected[np.argmin(distance)] = True
    weights = np.exp(-0.5 * np.square(distance[selected] / 0.13))
    return float(np.average(vertices[selected, 1], weights=weights))


def corner_bias(vertices: np.ndarray, uv: np.ndarray) -> float:
    """Return right-minus-left corner height in skull-local millimetres."""
    vertices = np.asarray(vertices)
    uv = np.asarray(uv)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or uv.shape != (len(vertices), 2):
        raise ValueError("vertices and UV correspondence must have shapes (n, 3) and (n, 2)")
    return _corner_height(vertices, uv, _RIGHT_CORNER) - _corner_height(vertices, uv, _LEFT_CORNER)


def _desired_shape(reference: np.ndarray, uv: np.ndarray) -> np.ndarray:
    normalized = (uv - _SHAPE_CENTER) / _SHAPE_RADII
    radius = np.linalg.norm(normalized, axis=1)
    support = _smoothstep((_SHAPE_LIMIT - radius) / 0.22)
    lip_region = ((uv[:, 0] >= 610.0) & (uv[:, 0] <= 935.0) &
                  (uv[:, 1] >= 655.0) & (uv[:, 1] <= 865.0))
    positive_side = _smoothstep((reference[:, 0] + 8.0) / 18.0)
    return -_SHAPE_DEPTH * np.exp(-0.5 * np.square(radius)) * support * positive_side * lip_region


def _frame_rows(native: np.ndarray, faces: np.ndarray, affected: np.ndarray,
                axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    triangles = faces[affected]
    points = native[triangles].astype(np.float64, copy=False)
    edge_a = points[:, 1] - points[:, 0]
    edge_b = points[:, 2] - points[:, 0]
    normal = np.cross(edge_a, edge_b)
    coeff_b = np.einsum("ij,ij->i", normal, np.cross(axis, edge_b))
    coeff_c = np.einsum("ij,ij->i", normal, np.cross(edge_a, axis))
    coeff_a = -coeff_b - coeff_c
    coefficients = np.column_stack((coeff_a, coeff_b, coeff_c))
    limits = -(1.0 - _MARGIN) * np.einsum("ij,ij->i", normal, normal)
    return triangles, coefficients, limits


def _project_halfspaces(shape: np.ndarray,
                        constraints: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> np.ndarray:
    """Project a field into sparse half-spaces and verify every row each sweep."""
    duals = [np.zeros(len(limits), dtype=np.float64) for _, _, limits in constraints]
    if all(np.all(np.einsum("ij,ij->i", coefficients, shape[indices]) >= limits)
           for indices, coefficients, limits in constraints):
        return shape

    worst = float("inf")
    for _ in range(2000):
        previous = shape.copy()
        for (indices, coefficients, limits), dual in zip(constraints, duals):
            norms = np.einsum("ij,ij->i", coefficients, coefficients)
            projected = np.einsum("ij,ij->i", coefficients, shape[indices])
            adjusted = projected + dual * norms
            active = np.flatnonzero((adjusted < limits - 1e-12) | (dual != 0.0))
            for row in active:
                norm = norms[row]
                if norm <= 1e-20:
                    if adjusted[row] < limits[row] - 1e-12:
                        raise RuntimeError("infeasible face-normal constraint has no movable coefficient")
                    continue
                ids = indices[row]
                coeff = coefficients[row]
                y = shape[ids] + dual[row] * coeff
                step = max(0.0, (limits[row] - float(np.dot(coeff, y))) / norm)
                shape[ids] = y + step * coeff
                dual[row] = -step

        worst = 0.0
        for indices, coefficients, limits in constraints:
            values = np.einsum("ij,ij->i", coefficients, shape[indices])
            row_scale = np.maximum(1.0, np.max(np.abs(shape[indices]), axis=1))
            scales = np.maximum.reduce((np.abs(limits), np.linalg.norm(coefficients, axis=1) * row_scale,
                                        np.full(len(limits), 1e-12)))
            worst = max(worst, float(np.max(np.maximum(0.0, limits - values) / scales,
                                             initial=0.0)))
        movement = float(np.max(np.abs(shape - previous), initial=0.0))
        scale = max(1.0, float(np.max(np.abs(shape), initial=0.0)))
        if worst <= 1e-10 and movement <= 1e-10 * scale:
            return shape
    raise RuntimeError(f"normal-preserving half-space projection did not converge: {worst:g}")


@lru_cache(maxsize=2)
def _solved_shape(reference_bytes: bytes, uv_bytes: bytes, vertex_count: int) -> np.ndarray:
    """Project one smooth target field into all 211 original delivery constraints."""
    from keelmove import oral

    reference = np.frombuffer(reference_bytes, dtype=np.float64).reshape(vertex_count, 3)
    uv = np.frombuffer(uv_bytes, dtype=np.float64).reshape(vertex_count, 2)
    field = _desired_shape(reference, uv)
    free = np.flatnonzero(field != 0.0)
    faces = oral.body_faces()
    affected = np.any(np.isin(faces, free), axis=1)
    shape = field.copy()
    constraints = []
    bind = oral._body()["studio_rest_head_state"]
    bind_rotation = Rotation.from_quat(bind[3:7])
    for key in ("003", "040"):
        study = oral._study(key)
        for frame, native in enumerate(study["v"]):
            index = int(study["indices"][frame])
            absolute = oral.head_transform(index)[0]
            axis = (absolute * bind_rotation.inv()).apply((0.0, 1.0, 0.0))
            triangles, coefficients, limits = _frame_rows(native, faces, affected, axis)
            coefficients[~np.isin(triangles, free)] = 0.0
            constraints.append((triangles, coefficients, limits))

    _project_halfspaces(shape, constraints)
    shape[np.setdiff1d(np.arange(vertex_count), free, assume_unique=True)] = 0.0
    return shape


def _registered_shape(reference: np.ndarray, uv: np.ndarray) -> np.ndarray:
    ref = np.ascontiguousarray(reference, dtype=np.float64)
    atlas = np.ascontiguousarray(uv, dtype=np.float64)
    return _solved_shape(ref.tobytes(), atlas.tobytes(), len(ref))


def correction(reference: np.ndarray, uv: np.ndarray, smirk: float = 0.0) -> np.ndarray:
    """Return one geometry-constrained neutral field; smirk=1 restores the source."""
    reference = np.asarray(reference, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    if reference.ndim != 2 or reference.shape[1] != 3 or uv.shape != (len(reference), 2):
        raise ValueError("reference and UV correspondence must have shapes (n, 3) and (n, 2)")
    if not np.isfinite(reference).all() or not np.isfinite(uv).all():
        raise ValueError("reference and UV correspondence must be finite")
    if not np.isfinite(smirk) or not 0.0 <= smirk <= 1.0:
        raise ValueError("smirk must be finite and in [0, 1]")
    result = np.zeros_like(reference)
    if smirk < 1.0:
        result[:, 1] = _registered_shape(reference, uv) * (1.0 - float(smirk))
    return result


def correct(vertices: np.ndarray, uv: np.ndarray, reference: np.ndarray | None = None,
            smirk: float = 0.0) -> np.ndarray:
    """Apply the same fixed neutral shape to any keyed speech pose."""
    vertices = np.asarray(vertices)
    reference = vertices if reference is None else np.asarray(reference)
    if vertices.shape != reference.shape:
        raise ValueError("keyed pose and neutral reference must have identical shapes")
    return vertices + correction(reference, uv, smirk).astype(vertices.dtype, copy=False)
