"""Sienna strand-level diffuse, specular, and rim lighting."""

import numpy as np

from human_face.scalp import smooth


def _unit(vector):
    return vector / np.maximum(1e-6, np.linalg.norm(vector, axis=-1, keepdims=True))


def _rotated_origin(yaw):
    angle = np.radians(yaw)
    pivot = np.array([0.0, 0.0, 67.0], dtype=np.float32)
    offset = np.asarray([0.0, 1630.0, 34.0], dtype=np.float32) - pivot
    return pivot + np.array([
        offset[0] * np.cos(angle) + offset[2] * np.sin(angle),
        offset[1],
        -offset[0] * np.sin(angle) + offset[2] * np.cos(angle),
    ], dtype=np.float32)


def fibers(q, hair, yaw, scale):
    """Return Sienna's per-point RGB colors and projected radii for a groom."""
    q = np.asarray(q, dtype=np.float32)
    if q.ndim != 3 or q.shape[2] != 3 or q.shape[1] < 2:
        raise ValueError("q must have shape (strands, samples>=2, 3)")
    count, samples, _ = q.shape
    required = {"lift", "bc", "shade", "width", "silver"}
    if not required.issubset(hair):
        raise ValueError(f"hair is missing required fields: {sorted(required - set(hair))}")
    if (np.shape(hair["lift"]) != (count, samples)
            or np.shape(hair["bc"]) != (count, 3)
            or np.shape(hair["shade"]) != (count,)
            or np.shape(hair["width"]) != (count,)
            or np.shape(hair["silver"]) != (count,)):
        raise ValueError("hair fields do not match q strand count and sample count")
    if not np.isfinite(q).all() or not np.isfinite(yaw) or not np.isfinite(scale) or scale < 0:
        raise ValueError("q, yaw, and scale must be finite, with nonnegative scale")

    t = np.linspace(0, 1, samples, dtype=np.float32)
    tangent = _unit(np.gradient(q, axis=1))
    height = hair["lift"]
    center = _rotated_origin(yaw)
    normal = _unit(q - center)
    light = _unit(np.array([-.54, .68, .51], dtype=np.float32))
    half = _unit(light + np.array([0, 0, 1], dtype=np.float32)).astype(np.float32)
    nd = np.clip(normal @ light, 0, 1)
    grazing = (1 - np.abs(normal[:, :, 2])) ** 2
    left_edge = smooth((-q[:, :, 0] - 8) / 24) * smooth((-normal[:, :, 0] - .04) / .28)
    right_edge = smooth((q[:, :, 0] - 15) / 34) * smooth((normal[:, :, 0] - .08) / .34)
    slope = tangent @ half
    arc = np.concatenate((
        np.zeros((len(q), 1), dtype=np.float32),
        np.cumsum(np.linalg.norm(np.diff(q, axis=1), axis=2), axis=1),
    ), axis=1)
    arc /= np.maximum(arc[:, -1:], 1e-6)
    lock_phase = (17.0 * hair["bc"][:, 0:1].astype(np.float32)
                  + 11.0 * hair["bc"][:, 1:2].astype(np.float32))
    twist = np.sin(lock_phase + 4.1 * arc + np.radians(yaw).astype(np.float32))
    glint_width = .105 + .018 * np.sin(lock_phase * .73)
    glint_center = .075 + .028 * np.sin(lock_phase * .41 + arc * 2.0)
    primary = (.82 + .28 * twist) * np.exp(-((slope - glint_center - .025 * twist) / glint_width) ** 2)
    secondary_center = -.205 + .045 * np.sin(lock_phase * .63 + arc * 1.7)
    secondary = (.34 + .18 * np.cos(lock_phase + arc * 5.0)) * np.exp(-((slope - secondary_center) / .15) ** 2)
    broad = .10 * (1.0 + .5 * np.sin(lock_phase * .57)) * np.exp(-((slope - .31) / .24) ** 2)
    shine = primary + secondary + broad
    depth = .50 + .50 * smooth(height / 12)
    strength = hair["shade"][:, None] * depth
    diffuse = (.46 + .43 * nd) * strength
    specular = (.24 + .48 * nd) * shine * strength * (.24 + .82 * smooth(height / 12))
    rim = grazing * (.25 + .75 * nd) * strength * (.68 + .75 * smooth(height / 10))
    amber_rim = rim * (.12 + .88 * left_edge)
    colors = np.stack((
        diffuse * 29.5 + specular * 53.5 + amber_rim * 105,
        diffuse * 17 + specular * 34 + amber_rim * 29.5 + right_edge * strength * 3.5,
        diffuse * 12 + specular * 20.5 + amber_rim * 13.5 + right_edge * strength * 10.0,
    ), axis=-1)
    colors += shine[:, :, None] * strength[:, :, None] * np.array([12, 7, 3], dtype=np.float32)
    hue = .5 + .5 * np.sin(2.1 * hair["bc"][:, 0:1] + .13 * hair["bc"][:, 1:2])
    colors[:, :, 0] *= .82 + .36 * hue
    colors[:, :, 1] *= .89 + .24 * (1 - hue)
    colors[:, :, 2] *= .90 + .16 * (1 - hue)
    colors[hair["silver"]] *= [ .95, 1.19, 1.37 ]
    radii = (hair["width"][:, None] * scale * (.10 + .90 * smooth(t * 3.6))
             * (1 - .91 * smooth((t - .54) / .49)))
    colors += (1 - smooth((q[:, :, 1] - 1625) / 53))[:, :, None] * np.array([9, 6, 4], dtype=np.float32)
    colors += (1 - smooth(t * 3.8))[None, :, None] * np.array([26, 15, 10], dtype=np.float32)
    return colors.astype(np.float32), radii.astype(np.float32)
