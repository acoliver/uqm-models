"""Image and mesh measurements for humanoid figures.

Images show figures on near-white backgrounds. Their points use image coordinates ``(x, y)`` (column, row). All lengths are
returned in centimetres via ``cm_per_px``. Mesh cuts keep the units of the
vertices, with y up.
"""
from __future__ import annotations

import math

import numpy as np


def silhouette_mask(image, threshold):
    """Boolean mask of dark figure pixels below ``threshold``.

    Accepts a 2-D grayscale array or an ``(H, W, channels)`` array (including
    a PIL image); for colour input the darkest channel decides, so a figure
    on a near-white background is isolated in any channel.
    """
    if not math.isfinite(float(threshold)) or not 0 <= float(threshold) <= 255:
        raise ValueError("threshold must be finite and in [0, 255]")
    array = np.asarray(image)
    if array.ndim == 3:
        array = array[..., :3].min(axis=-1)
    elif array.ndim != 2:
        raise ValueError("image must be a 2-D array or an (H, W, channels) array")
    return array < threshold


def segment_length(p, q, cm_per_px):
    """Euclidean length between points ``p`` and ``q`` in centimetres."""
    _check_scale(cm_per_px)
    return float(np.linalg.norm(_point(q) - _point(p)) * cm_per_px)


def perpendicular_width(mask, center, direction, cm_per_px):
    """Width of the mask across ``direction`` at ``center``, in centimetres.

    Walks one pixel at a time along the line perpendicular to ``direction``
    and stops at the first background pixel or image border, so a figure
    touching the border is measured safely. Returns 0.0 when ``center`` is
    outside the mask.
    """
    _check_scale(cm_per_px)
    array = np.asarray(mask, dtype=bool)
    if array.ndim != 2:
        raise ValueError("mask must be a 2-D array")
    direction = _point(direction)
    norm = float(np.linalg.norm(direction))
    if norm <= 0:
        raise ValueError("direction must be nonzero")
    perp = np.array([-direction[1], direction[0]]) / norm
    cx, cy = _point(center)
    if not _inside(array, cx, cy) or not array[int(round(cy)), int(round(cx))]:
        return 0.0
    extent = 0
    for sign in (1, -1):
        step = 1
        while _inside(array, cx + sign * step * perp[0], cy + sign * step * perp[1]) and \
                array[int(round(cy + sign * step * perp[1])),
                      int(round(cx + sign * step * perp[0]))]:
            extent += 1
            step += 1
    return float((extent + 1) * cm_per_px)


def level_cut(vertices, edges, weight, level):
    """Points where edges cross the height ``level``, on skin whose interpolated ``weight`` is over half."""
    height = vertices[:, 1] - level
    start, end = edges.T
    crossing = height[start] * height[end] < 0
    start, end = start[crossing], end[crossing]
    along = height[start] / (height[start] - height[end])
    inside = weight[start] * (1 - along) + weight[end] * along > .5
    points = vertices[start] + (vertices[end] - vertices[start]) * along[:, None]
    return points[inside]


def trunk_cut(vertices, edges, torso, landmarks, fraction):
    """``level_cut`` of the torso at a fraction of the way from the hip joints up to the shoulder joints."""
    hips, shoulders = ((landmarks["l_" + joint][0][1] + landmarks["r_" + joint][0][1]) / 2
                       for joint in ("hip", "shoulder"))
    return level_cut(vertices, edges, torso, hips + fraction * (shoulders - hips))


def ellipse_girth(width, depth):
    """Circumference of an ellipse with the given full width and depth.

    Uses Ramanujan's first approximation with semi-axes ``width / 2`` and
    ``depth / 2``; a circle reduces to ``pi * width``.
    """
    for name, value in (("width", width), ("depth", depth)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{name} must be finite and positive")
    a, b = float(width) / 2.0, float(depth) / 2.0
    return math.pi * (3.0 * (a + b) - math.sqrt((3.0 * a + b) * (a + 3.0 * b)))


def length_interval(p, q, sigma_px, cm_per_px, seed, samples=2000):
    """5/50/95 percentiles of segment length under landmark jitter.

    Each endpoint is perturbed independently with Gaussian noise of
    ``sigma_px`` pixels; the same seed reproduces the same interval.
    """
    _check_scale(cm_per_px)
    if isinstance(sigma_px, bool) or not isinstance(sigma_px, (int, float)) \
            or not math.isfinite(float(sigma_px)) or float(sigma_px) < 0:
        raise ValueError("sigma_px must be finite and nonnegative")
    if int(samples) <= 0:
        raise ValueError("samples must be positive")
    p, q = _point(p), _point(q)
    rng = np.random.default_rng(seed)
    p_samples = p + rng.normal(0.0, float(sigma_px), size=(int(samples), 2))
    q_samples = q + rng.normal(0.0, float(sigma_px), size=(int(samples), 2))
    lengths = np.linalg.norm(q_samples - p_samples, axis=1) * cm_per_px
    p5, p50, p95 = np.percentile(lengths, (5, 50, 95))
    return {"p5": float(p5), "p50": float(p50), "p95": float(p95)}


def _point(value):
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise ValueError("point must be a finite 2-vector")
    return point


def _check_scale(cm_per_px):
    if isinstance(cm_per_px, bool) or not isinstance(cm_per_px, (int, float)) \
            or not math.isfinite(float(cm_per_px)) or float(cm_per_px) <= 0:
        raise ValueError("cm_per_px must be finite and positive")


def _inside(array, x, y):
    return 0 <= int(round(x)) < array.shape[1] and 0 <= int(round(y)) < array.shape[0]
