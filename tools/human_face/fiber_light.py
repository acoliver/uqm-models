"""Strand-level diffuse, specular, and rim lighting for portrait hair."""

import numpy as np

from human_face.scalp import ORIGIN, smooth


def _unit(vector):
    return vector / np.maximum(1e-6, np.linalg.norm(vector, axis=-1, keepdims=True))


def fibers(q, hair, yaw, scale):
    """Return per-point RGB colors and projected radii for a groom."""
    q = np.asarray(q, dtype=np.float32)
    if q.ndim != 3 or q.shape[2] != 3 or q.shape[1] < 2:
        raise ValueError("q must have shape (strands, samples>=2, 3)")
    count, samples, _ = q.shape
    required = {"lift", "bc", "shade", "width", "silver"}
    if not required.issubset(hair):
        raise ValueError(f"hair is missing required fields: {sorted(required - set(hair))}")
    if (np.shape(hair["lift"]) != (count, samples) or
            np.shape(hair["bc"]) != (count, 3) or
            np.shape(hair["shade"]) != (count,) or
            np.shape(hair["width"]) != (count,) or
            np.shape(hair["silver"]) != (count,)):
        raise ValueError("hair fields do not match q strand count and sample count")
    if not np.isfinite(q).all() or not np.isfinite(scale) or scale < 0:
        raise ValueError("q and scale must be finite, with nonnegative scale")

    t = np.linspace(0, 1, samples, dtype=np.float32)
    tangent = _unit(np.gradient(q, axis=1))
    height = hair["lift"]
    angle = np.radians(yaw).astype(np.float32)
    pivot = np.array([0.0, 0.0, 67.0], dtype=np.float32)
    origin = ORIGIN[None, :].astype(np.float32)
    offset = origin - pivot
    center = pivot + np.column_stack((offset[:, 0] * np.cos(angle) + offset[:, 2] * np.sin(angle),
                                      offset[:, 1],
                                      -offset[:, 0] * np.sin(angle) + offset[:, 2] * np.cos(angle)))
    normal = _unit(q - center)
    light = _unit(np.array([-.54, .68, .51], dtype=np.float32))
    half = _unit(light + np.array([0, 0, 1], dtype=np.float32))
    nd = np.clip(normal @ light, 0, 1)
    grazing = (1 - np.abs(normal[:, :, 2])) ** 2
    slope = tangent @ half
    twist = np.sin(31 * hair["bc"][:, 0:1].astype(np.float32) + 5 * t[None, :] + angle)
    shine = ((.87 + .19 * twist) * np.exp(-((slope - .085 - .035 * twist) / .148) ** 2) +
             (.42 + .17 * twist) * np.exp(-((slope + .21) / .205) ** 2))
    depth = .50 + .50 * smooth(height / 12)
    strength = hair["shade"][:, None] * depth
    diffuse = (.46 + .43 * nd) * strength
    specular = (.24 + .48 * nd) * shine * strength * (.24 + .82 * smooth(height / 12))
    rim = grazing * (.25 + .75 * nd) * strength * (.68 + .75 * smooth(height / 10))
    colors = np.stack((diffuse * 28 + specular * 47 + rim * 44,
                       diffuse * 17 + specular * 32 + rim * 24,
                       diffuse * 13 + specular * 22 + rim * 12), axis=-1)
    colors[hair["silver"]] *= [ .95, 1.19, 1.37 ]
    radii = hair["width"][:, None] * scale * (.10 + .90 * smooth(t * 3.6)) * (1 - .91 * smooth((t - .54) / .49))
    colors += (1 - smooth((q[:, :, 1] - 1625) / 53))[:, :, None] * np.array([9, 6, 4], dtype=np.float32)
    colors += (1 - smooth(t * 3.8))[None, :, None] * np.array([26, 15, 10], dtype=np.float32)
    return colors.astype(np.float32), radii.astype(np.float32)
