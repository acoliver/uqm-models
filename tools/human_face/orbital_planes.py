"""Optional, bounded material responses for the upper Commander portrait."""

from dataclasses import dataclass

import numpy as np


def _smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _oval(x, y, cx, cy, sx, sy):
    return np.exp(-((x - cx) / sx) ** 4 - ((y - cy) / sy) ** 4)


def _points(value, name, columns):
    result = np.asarray(value, dtype=float)
    if result.ndim != 2 or result.shape[1] != columns:
        raise ValueError(f"{name} must have shape (n, {columns})")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite values")
    return result


@dataclass(frozen=True)
class OrbitalPlanes:
    """Independent, opt-in response strengths, each clamped to [0, 1]."""

    brow: float = 0.0
    lid: float = 0.0
    cheek: float = 0.0


COMMANDER = OrbitalPlanes(1.0, 1.0, 1.0)


def _strength(value):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("orbital-plane controls must be finite")
    return float(np.clip(value, 0.0, 1.0))


def _visibility(p, visibility, yaw):
    visible = np.asarray(visibility, dtype=float)
    if visible.shape != (len(p),):
        raise ValueError("visibility must have one value per point")
    if not np.isfinite(visible).all() or not np.isfinite(float(yaw)):
        raise ValueError("visibility and yaw must be finite")
    frontal = _smooth((55.0 - abs(float(yaw))) / 15.0)
    return np.clip(visible, 0.0, 1.0) * frontal


def shape_uv(p, uv, visibility, yaw, controls):
    """After expression registration, gently flatten and lower the registered brow crest."""
    points = _points(p, "p", 3)
    coordinates = _points(uv, "uv", 2)
    if len(coordinates) != len(points):
        raise ValueError("p and uv must contain the same number of points")
    visible = _visibility(points, visibility, yaw)
    amount = _strength(controls.brow)
    result = coordinates.copy()
    if amount == 0.0 or not len(points):
        return result

    x, y, _ = points.T
    # Positive source v lifts a feature. Lift the medial end while easing
    # the crest down. Expand source height across the hair to thin its edge.
    a = np.abs(x)
    brow = _smooth((y-1631.)/6.) * _smooth((1660.-y)/15.)
    brow *= _smooth((a-4.)/8.) * _smooth((57.-a)/14.) * visible
    drop = 1.04*_smooth((a-16.)/14.) - .52*_smooth((20.-a)/8.)
    result[:, 1] -= amount*brow*(drop + .075*np.clip(y-1640., -7., 7.))
    return result


def shade(p, normals, visibility, yaw, rgb, controls):
    """Apply local brow, lower-lid and cheek responses after the caller's lighting."""
    points = _points(p, "p", 3)
    normal = _points(normals, "normals", 3)
    color = _points(rgb, "rgb", 3)
    count = len(points)
    if len(normal) != count or len(color) != count:
        raise ValueError("p, normals, and rgb must contain the same number of rows")
    visible = _visibility(points, visibility, yaw)
    brow_amount = _strength(controls.brow)
    lid_amount = _strength(controls.lid)
    cheek_amount = _strength(controls.cheek)
    result = color.copy()
    if not count or not (brow_amount or lid_amount or cheek_amount):
        return result

    x, y, _ = points.T
    a = np.abs(x)
    # The response follows the already-lit face; frontal-facing planes receive
    # full strength and grazing planes fade smoothly rather than changing hue.
    lighting = 0.68 + 0.32 * np.clip(normal[:, 2], 0.0, 1.0)

    if brow_amount:
        brow = _oval(a, y, 29., 1642., 24., 10.)
        brow *= _smooth((y-1630.)/6.) * _smooth((1661.-y)/7.)
        brow *= _smooth((a-3.)/9.) * _smooth((60.-a)/10.)
        inner = _smooth((26.-a)/13.)
        weight = brow_amount*brow*visible*lighting*(.105+.07*inner)
        result += weight[:, None]*([128., 81., 59.]-color)
        # Local strand flow: steeper near the root, flatter over the arch.
        arc = y - 1640. + .012*(a-34.)**2
        strand = np.sin(4.1*arc + .32*x + np.sin(.61*x))
        strand += .67*np.sin(5.3*arc - .46*x + np.sin(.38*y + .72*x))
        ink = _smooth((116.-color[:, 1])/81.) * brow * visible
        result += (brow_amount*ink*strand)[:, None]*[6., 4., 2.]

    if lid_amount:
        lower_lid = _oval(a, y, 32.0, 1617.5, 14.0, 3.2)
        lower_lid *= _smooth((y - 1612.0) / 2.0) * _smooth((1620.0 - y) / 2.0)
        lower_lid *= visible * lighting * _smooth((53.-a)/10.) * _smooth((a-12.)/7.)
        lower_lid *= .19+.81*_smooth((x+15.)/30.)
        # A low-amplitude warm fill softens the crease without reaching the iris.
        result += (lid_amount * lower_lid)[:, None] * np.array([24., 20., 15.])

    if cheek_amount:
        upper = _oval(a, y, 36.0, 1607.0, 17.0, 6.0)
        trough = _oval(a, y, 36.0, 1596.0, 17.0, 8.5)
        cheek_gate = _smooth((y - 1586.0) / 4.0) * _smooth((1614.0 - y) / 5.0)
        cheek_gate *= _smooth((18.0 - np.abs(a - 36.0)) / 5.0)
        upper *= cheek_gate * visible * lighting
        trough *= cheek_gate * visible * lighting
        # Compress the bright red mound and lift the adjacent dark trough.
        result -= (cheek_amount * upper)[:, None] * np.array([16., 8., 6.])
        result += (cheek_amount * trough)[:, None] * np.array([27., 15., 10.])
        # Diffuse the hard reflected hotspot, retaining fine skin grain.
        excess = np.maximum(0., color[:, 1]-95.)
        result -= (cheek_amount * cheek_gate * visible * excess)[:, None] * [.33, .31, .28]

    return result
