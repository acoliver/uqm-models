"""Curved, Tide-sampled gold forehead circlet rendered into the recovery buffers."""
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

_TIDE = Path(__file__).resolve().parents[2] / "port" / "tide.png"


def geometry():
    """Return editable world-mm centerlines for the bands and sun medallion."""
    theta = np.linspace(-1.18, 1.18, 241, dtype=np.float32)
    x = 478.0 + 132.0 * np.sin(theta)
    y = 316.0 + 29.0 * (1.0 - np.cos(theta))
    z = 171.0 + 16.0 * np.cos(theta)
    bands = np.stack([np.stack([x, y + offset, z], axis=1) for offset in (-5.1, 5.1)])
    angle = np.linspace(0, 2 * np.pi, 97, dtype=np.float32)
    radius = 13.0
    disc = np.stack([478.0 + radius * np.cos(angle),
                     316.0 + radius * np.sin(angle),
                     np.full_like(angle, 211.0)], axis=1)
    return bands, disc


@lru_cache(maxsize=1)
def _material():
    image = cv.imread(str(_TIDE), cv.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read supplied Tide jewelry material: {_TIDE}")
    return image[:, :, ::-1].copy()


def _triangle(im, zbuf, cam, vertices, uv, source):
    projected = vertices @ cam[:3] + cam[3]
    h, w = zbuf.shape
    x0 = max(0, int(np.floor(projected[:, 0].min())))
    x1 = min(w - 1, int(np.ceil(projected[:, 0].max())))
    y0 = max(0, int(np.floor(projected[:, 1].min())))
    y1 = min(h - 1, int(np.ceil(projected[:, 1].max())))
    if x0 > x1 or y0 > y1:
        return
    p = projected[:, :2]
    denom = ((p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0])
             + (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1]))
    if abs(denom) < 1e-7:
        return
    yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    a = ((p[1, 1] - p[2, 1]) * (xx - p[2, 0])
         + (p[2, 0] - p[1, 0]) * (yy - p[2, 1])) / denom
    b = ((p[2, 1] - p[0, 1]) * (xx - p[2, 0])
         + (p[0, 0] - p[2, 0]) * (yy - p[2, 1])) / denom
    c = 1.0 - a - b
    inside = (a >= -1e-5) & (b >= -1e-5) & (c >= -1e-5)
    depth = a * projected[0, 2] + b * projected[1, 2] + c * projected[2, 2]
    region_z = zbuf[y0:y1 + 1, x0:x1 + 1]
    mask = inside & (depth > region_z)
    if not mask.any():
        return
    tex_u = a * uv[0, 0] + b * uv[1, 0] + c * uv[2, 0]
    tex_v = a * uv[0, 1] + b * uv[1, 1] + c * uv[2, 1]
    colors = cv.remap(source, tex_u.astype(np.float32), tex_v.astype(np.float32),
                      cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    region_z[mask] = depth[mask]
    region_im = im[y0:y1 + 1, x0:x1 + 1]
    region_im[mask] = colors[mask]


def _strip(im, zbuf, cam, points, tex_y):
    source = _material()
    # Each band is a swept elliptical strip, not a screen-space overlay.
    width = 1.35
    edges = np.stack([points + [0, -width, 0], points + [0, width, 0]])
    u = np.linspace(307.0, 1094.0, points.shape[0], dtype=np.float32)
    t = np.linspace(0.0, 1.0, points.shape[0], dtype=np.float32)
    source_y = (tex_y + 30.0 * (1.0 - t) ** 2 + 14.0 * t ** 2
                if tex_y < 150.0 else tex_y + 34.0 * (1.0 - t) ** 2 + 27.0 * t ** 2)
    for i in range(points.shape[0] - 1):
        v0 = np.array([source_y[i] - 8.0, source_y[i] + 8.0], np.float32)
        v1 = np.array([source_y[i + 1] - 8.0, source_y[i + 1] + 8.0], np.float32)
        quads = ((edges[0, i], edges[0, i + 1], edges[1, i + 1], edges[1, i]),)
        for q in quads:
            uv4 = np.array([[u[i], v0[0]], [u[i + 1], v1[0]],
                            [u[i + 1], v1[1]], [u[i], v0[1]]], np.float32)
            _triangle(im, zbuf, cam, np.array([q[0], q[1], q[2]]), uv4[[0, 1, 2]], source)
            _triangle(im, zbuf, cam, np.array([q[0], q[2], q[3]]), uv4[[0, 2, 3]], source)


def _medallion(im, zbuf, cam, center):
    source = _material()
    # The photographed central sun is preserved as the medallion's actual material.
    cx, cy = 665.0, 132.0
    radius = 80.0
    angles = np.linspace(0, 2 * np.pi, 193, dtype=np.float32)
    rim = np.stack([center[0] + 13.0 * np.cos(angles),
                    center[1] + 13.0 * np.sin(angles),
                    np.full_like(angles, center[2])], axis=1)
    center_uv = np.array([cx, cy], np.float32)
    uv_rim = np.stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)], axis=1)
    for i in range(len(angles) - 1):
        _triangle(im, zbuf, cam, np.array([center, rim[i], rim[i + 1]]),
                  np.array([center_uv, uv_rim[i], uv_rim[i + 1]]), source)


def draw(im, z, cam):
    """Depth-rasterize the gold mesh in place; rows project as v @ cam[:3] + cam[3]."""
    bands, _ = geometry()
    for index, points in enumerate(bands):
        _strip(im, z, cam, points, 123.0 if index == 0 else 174.0)
    center = np.array([478.0, 316.0, 193.0], dtype=np.float32)
    _medallion(im, z, cam, center)
