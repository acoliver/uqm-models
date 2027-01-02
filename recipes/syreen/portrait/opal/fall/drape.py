"""Long, layered shoulder and back drape for the seated Opal portrait."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from opal import finish, recovery as r

_FINISH_WAVES = finish.waves

_HEAD = np.array([487.73666, 179.62073, 78.360245], dtype=np.float64)


def _guide(side: float, layer: int) -> np.ndarray:
    """Flow from the temple, over the shoulder, and down the resting back."""
    spread = layer - 2.5
    x = 478.0 + side * (16.0 + layer * 8.0)
    z = 166.0 - layer * 7.0
    return np.array([
        [x, 331.0 + layer * 1.8, z],
        [x + side * 25.0, 350.0 + layer * 1.2, z + 12.0],
        [478.0 + side * (72.0 + spread * 2.0), 344.0 + spread * 3.0, z + 3.0],
        [478.0 + side * (91.0 + spread * 2.5), 302.0 + spread * 3.5, z - 14.0],
        [478.0 + side * (82.0 + spread * 3.0), 252.0 + spread * 4.0, z - 28.0],
        [478.0 + side * (95.0 + spread * 4.0), 204.0 + spread * 5.0, z - 48.0],
        [478.0 + side * (76.0 + spread * 5.0), 154.0 + spread * 5.5, z - 76.0],
        [478.0 + side * (89.0 + spread * 7.0), 103.0 + spread * 6.0, z - 105.0],
        [478.0 + side * (65.0 + spread * 8.0), 58.0 + spread * 7.0, z - 123.0],
    ], dtype=np.float64)


def _catmull(control: np.ndarray, count: int) -> np.ndarray:
    padded = np.concatenate((control[:1], control, control[-1:]), axis=0)
    segments = len(control) - 1
    u = np.linspace(0.0, segments, count)
    index = np.minimum(u.astype(np.int64), segments - 1)
    t = (u - index)[:, None]
    p0, p1, p2, p3 = (padded[index + i] for i in range(4))
    return .5 * ((2*p1) + (-p0+p2)*t + (2*p0-5*p1+4*p2-p3)*t**2
                 + (-p0+3*p1-3*p2+p3)*t**3)


@lru_cache(maxsize=1)
def _rest() -> dict[str, np.ndarray]:
    base = _FINISH_WAVES()
    hair = {key: np.array(value, copy=True) for key, value in base.items()}
    v = r.s.model()['v'].astype(np.float64)
    head_ids = r.s.still.head()['ids']
    scalp = v[head_ids]
    scalp_tree = cKDTree(scalp)
    body_tree = cKDTree(v)
    rng = np.random.default_rng(90731)
    count = 420
    samples = hair['points'].shape[1]
    u = np.linspace(0.0, 1.0, samples)[None, :, None]
    added_points = []
    added_ids = []
    added_shade = []
    for side in (-1.0, 1.0):
        for layer in range(6):
            guide = _guide(side, layer)
            center = _catmull(guide, samples)
            root_targets = guide[0] + rng.normal(0, [4., 3., 4.], (count, 3))
            ids = head_ids[scalp_tree.query(root_targets)[1]]
            # Each strand has its own root, wave phase, width and pinned tip.
            root = v[ids]
            phase = rng.uniform(0.0, 2*np.pi, (count, 1, 3))
            width = rng.uniform(2.4, 6.5, (count, 1, 1))
            wave = np.sin(u * rng.uniform(15.0, 23.0, (count, 1, 1)) + phase)
            wave += .35 * np.sin(u * rng.uniform(29.0, 39.0, (count, 1, 1)) + phase * .7)
            axis = np.gradient(center, axis=0)
            tangent = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-8)
            side_axis = np.cross(tangent, np.array([0., 0., 1.]))
            side_axis /= np.maximum(np.linalg.norm(side_axis, axis=1, keepdims=True), 1e-8)
            normal_axis = np.cross(tangent, side_axis)
            normal_axis /= np.maximum(np.linalg.norm(normal_axis, axis=1, keepdims=True), 1e-8)
            offset = (side_axis[None] * wave * width
                      + normal_axis[None] * np.sin(u * 11.0 + phase[:, :, :1]) * width * .55)
            offset *= np.sin(np.pi * u) ** .72
            strands = center[None] + offset
            # A shallow forward bow lets the outer layers cross the shoulders
            # before they settle onto the back at their individually pinned tips.
            strands[:, :, 2] += 34.0 * np.sin(np.pi * u[:, :, 0]) ** .65
            # Roots snap to scalp vertices; tips settle on the nearest back vertex.
            strands += (root[:, None] - strands[:, :1]) * np.exp(-u * 27.0)
            ends = center[-1] + rng.normal(0, [10., 8., 9.], (count, 3))
            end_ids = body_tree.query(ends)[1]
            tips = v[end_ids]
            taper = u[:, :, 0] ** 4
            strands += (tips[:, None] - strands[:, -1:]) * taper[:, :, None]
            strands[:, 0] = root
            strands[:, -1] = tips
            added_points.append(strands.astype(np.float32))
            added_ids.append(ids)
            added_shade.append(rng.lognormal(-.06, .22, count).astype(np.float32))
    hair['points'] = np.concatenate([hair['points'], *added_points])
    hair['scalp_ids'] = np.concatenate([hair['scalp_ids'], *added_ids])
    hair['orange'] = np.concatenate([hair['orange'], np.zeros(sum(map(len, added_ids)), bool)])
    hair['shade'] = np.concatenate([hair['shade'], *added_shade])
    return hair


def waves(rotation: np.ndarray | None = None,
          translation: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Return rooted fibers with optional relative c_head motion in millimetres.

    Rotation is a 3x3 column-vector rotation relative to the day-bed rest pose;
    translation is its millimetre delta. Hair follows fully at the scalp and
    smoothly fades to zero motion at tips pinned to the back.
    """
    rot = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
    delta = np.zeros(3) if translation is None else np.asarray(translation, dtype=np.float64)
    if rot.shape != (3, 3) or not np.isfinite(rot).all():
        raise ValueError('rotation must be a finite 3x3 matrix')
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError('translation must be a finite 3-vector in millimetres')
    rest = _rest()
    result = {key: value.copy() for key, value in rest.items()}
    if np.array_equal(rot, np.eye(3)) and not np.any(delta):
        return result
    points = result['points']
    u = np.linspace(0.0, 1.0, points.shape[1], dtype=np.float64)[None, :, None]
    follow = (1.0 - u) ** 2 * (1.0 + 2.0 * u)
    relative = points.astype(np.float64) - _HEAD
    rotated = relative @ rot.T + _HEAD
    points[:] = (points.astype(np.float64) + follow * (rotated - points + delta)).astype(np.float32)
    return result
