"""Texture-registered eyelid closure for the supplied Studio face."""

import numpy as np


# (iris x, iris y, eye half-width, open lid gap) in Studio atlas pixels.
_EYES = ((575.0, 447.0, 75.0, 34.0), (868.0, 419.0, 77.0, 37.0))


def _amount(value):
    return float(np.clip(value, 0.0, 1.0))


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _curves(x, eye):
    cx, cy, half_width, gap = eye
    u = np.clip((x - cx) / half_width, -1.0, 1.0)
    bow = u * u
    upper = cy - gap * 0.5 + gap * 0.48 * bow
    lower = cy + gap * 0.5 - gap * 0.42 * bow
    return upper, lower, u


def blink(v, amount, rotation):
    """Return a copied Daybreakfit surface with smooth, localized lid motion."""
    source = np.asarray(v)
    out = source.copy()
    amount = _amount(amount)
    if amount == 0.0 or len(source) < 18439:
        return out

    from opal.skin import skin_render

    head = skin_render.still.head()
    projected = np.asarray(head['projected'], dtype=float)
    ids = np.asarray(head['ids'], dtype=np.intp)
    rot = np.asarray(rotation, dtype=float)
    if rot.shape != (3, 3):
        raise ValueError('rotation must be a 3x3 head-local-to-world matrix')
    vertical = rot[:, 1]
    norm = np.linalg.norm(vertical)
    if not np.isfinite(vertical).all() or norm < 1.e-8:
        raise ValueError('rotation must contain a finite head vertical axis')
    vertical = vertical / norm

    x, y, depth = projected.T
    delta = np.zeros((len(ids), 3), dtype=float)
    for eye in _EYES:
        cx, cy, half_width, gap = eye
        upper, lower, u = _curves(x, eye)
        horizontal = _smoothstep((1.0 - np.abs(u)) / 0.28)
        # Only the exposed front skin can form an eyelid; rear scalp vertices
        # share some atlas projections but are separated by actual depth.
        front = _smoothstep((depth + 520.0) / 70.0)
        upper_band = np.exp(-((y - upper) / 13.0) ** 2)
        lower_band = np.exp(-((y - lower) / 13.0) ** 2)
        region = np.exp(-((y - cy) / (gap * 1.85)) ** 4)
        upper_move = amount * 1.35 * horizontal * front * upper_band
        lower_move = amount * 0.95 * horizontal * front * lower_band
        # A small shared orbital response avoids a rigid sliding strip while
        # keeping the visible displacement under two millimetres.
        settle = amount * 0.18 * horizontal * front * region
        delta += (upper_move - lower_move - settle)[:, None] * vertical
    out[ids] += delta.astype(out.dtype, copy=False)
    return out


def atlas(texture, amount):
    """Return an independent float RGBA Studio atlas with curved lids closed."""
    source = np.asarray(texture)
    if source.ndim != 3 or source.shape[2] != 4:
        raise ValueError('texture must be an HxWx4 RGBA array')
    out = source.astype(np.float32, copy=True)
    amount = _amount(amount)
    if amount == 0.0:
        return out

    import cv2

    yy, xx = np.mgrid[:source.shape[0], :source.shape[1]]
    original = source[..., :3].astype(np.float32)
    result = original.copy()
    for eye in _EYES:
        cx, cy, half_width, gap = eye
        upper, lower, u = _curves(xx.astype(float), eye)
        aperture_top = upper + amount * (lower - upper) * 0.5
        aperture_bottom = lower - amount * (lower - upper) * 0.5
        inside = (np.abs(xx - cx) <= half_width) & (yy >= upper) & (yy <= lower)
        upper_moving = inside & (yy <= aperture_top)
        lower_moving = inside & (yy >= aperture_bottom)
        moving = upper_moving | lower_moving
        if amount >= 1.0:
            moving = inside
            upper_moving = moving & (yy <= (upper + lower) * 0.5)
            lower_moving = moving & ~upper_moving
        if not np.any(moving):
            continue

        mask = moving.astype(np.uint8) * 255
        target = cv2.inpaint(np.rint(original).clip(0, 255).astype(np.uint8),
                             mask, 8.0, cv2.INPAINT_TELEA).astype(np.float32)
        edge_distance = cv2.distanceTransform(moving.astype(np.uint8), cv2.DIST_L2, 3)
        feather = _smoothstep(edge_distance / 3.2)
        blend = (moving * feather)[..., None]
        result = result * (1.0 - blend) + target * blend

        # Retain one narrow lash seam along the hand-ground upper lid curve.
        dark = original.mean(axis=2) < 76.0
        lash = (np.abs(yy - upper) <= 1.0) & (np.abs(u) < 0.91) & dark
        result[lash] = original[lash]

    out[..., :3] = np.clip(result, 0.0, 255.0)
    out[..., 3] = source[..., 3]
    return out
