"""A restrained optional warm key for the registered Commander portrait."""

import numpy as np


def _smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _gaussian(value, center, width):
    return np.exp(-((value - center) / width) ** 2)


def apply(p, normal, yaw, c, amount):
    """Return an RGB copy with a subtle, camera-space portrait lighting accent.

    Points use the portrait's model-millimeter coordinates and normals are in
    camera space. The color response is deliberately restricted to the central
    face, leaving ears, neck, and body on their existing material response.
    """
    points = np.asarray(p, dtype=np.float64)
    normals = np.asarray(normal, dtype=np.float64)
    color = np.asarray(c, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or
            normals.shape != points.shape or color.shape != points.shape):
        raise ValueError("p, normal, and c must be matching N x 3 arrays")
    if not all(np.isfinite(value).all() for value in (points, normals, color)):
        raise ValueError("lighting inputs must be finite")
    yaw = float(yaw)
    amount = float(amount)
    if not np.isfinite(yaw) or not np.isfinite(amount):
        raise ValueError("yaw and amount must be finite")
    result = color.copy()
    strength = float(np.clip(amount, 0.0, 1.0))
    if strength == 0.0 or not len(points):
        return result

    x, y, z = points.T
    ax = np.abs(x)
    # The face boundary excludes the ears and fades before the neck transition.
    face = (_smooth((y - 1494.0) / 24.0) * _smooth((1680.0 - y) / 18.0) *
            _smooth((77.0 - ax) / 9.0) * _smooth((z - 38.0) / 17.0))
    front_yaw = 1.0 - _smooth((abs(np.clip(yaw, -90.0, 90.0)) - 52.0) / 38.0)
    face *= front_yaw * _smooth((y - 1570.) / 10.)
    face *= 1. - _smooth((y - 1630.) / 5.) * _smooth((56. - ax) / 10.)
    if not np.any(face):
        return result

    # The painted alar streak is a small, soft red-orange patch, not a hard mask.
    nose = (_gaussian(x, -8.0, 5.5) * _gaussian(y, 1589.0, 11.0) *
            _smooth((z - 102.) / 32.) * face)
    result -= (strength * nose)[:, None] * np.array([14., 3., -1.])

    # Narrow the warm cheek wash from its broad interior toward the silhouette.
    left_cheek = (_gaussian(y, 1594.0, 30.0) * _gaussian(z, 105.0, 24.0) *
                  _smooth((-x - 8.0) / 15.0) * _smooth((66.0 + x) / 13.0) * face)
    left_cheek *= _smooth((1618.-y)/10.)
    result -= (strength * left_cheek)[:, None] * np.array([12., 3., -1.])

    # A directional grazing key favors camera-left facial planes and temples.
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    grazing = np.maximum(n @ np.array([-0.91, 0.12, 0.39]), 0.0) ** 2
    silhouette = _smooth((-x - 24.0) / 12.0) * _smooth((70.0 + x) / 12.0)
    temple_and_cheek = (_smooth((y - 1510.0) / 18.0) *
                        _smooth((1668.0 - y) / 24.0) *
                        _gaussian(z, 111.0, 42.0))
    rim = face * silhouette * temple_and_cheek * grazing * _smooth((ax-32.)/9.)
    result += (strength * rim)[:, None] * np.array([19., 12., 6.])

    # Lift existing cool reflections as a broad, low-amplitude eye-area response.
    eye_area = (_gaussian(ax, 32.0, 17.0) * _gaussian(y, 1625.0, 11.0) *
                _gaussian(z, 112.0, 19.0) * face)
    reflection = eye_area * np.maximum(n @ np.array([0.08, 0.28, 0.96]), 0.0) ** 5
    result += (strength * reflection)[:, None] * np.array([.7, 1., 1.6])
    return np.clip(result, 0.0, 255.0)
