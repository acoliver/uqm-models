"""Sparse, model-space weathering for static portrait skin."""

import numpy as np


def _fade(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


def _hash(i, j):
    return np.mod(np.sin(i * 127.1 + j * 311.7) * 43758.5453, 1.)


def _stubble(x, y, z):
    a = np.abs(x)
    region = _fade((y - 1508.) / 10.) * _fade((1570. - y) / 9.)
    region *= _fade((z - 72.) / 20.) * _fade((58. - a) / 9.)
    # Leave the moustache/lip seam clear; the cheek and jaw remain connected.
    lip_clear = _fade((a - 22.) / 6.) + _fade((1538. - y) / 5.)
    region *= np.clip(lip_clear, 0., 1.)

    across = (x - .28 * np.tanh(x / 16.) * (y - 1535.) + .09 * z) / 2.65
    # Follow the turn below the mentalis. A planar projection stretches
    # a short stroke into a line where the skin becomes nearly horizontal.
    wrap = _fade((1527. - y) / 15.) * _fade((z - 110.) / 26.)
    along = (y + .16 * a + .66 * wrap * (z - 151.)) / 5.2
    col, row = np.floor(across), np.floor(along)
    seed = _hash(col, row)
    phase = _hash(col + 71., row - 19.)
    t = along - row - (.08 + .34 * phase)
    length = .30 + .48 * _hash(col - 13., row + 47.)
    lateral = across - col - (.18 + .64 * seed) - (.28 * seed - .14) * t
    width = .075 + .055 * _hash(col + 9., row + 5.)
    ends = _fade(t / .12) * _fade((length - t) / .16)
    ends *= _fade((row + 1. - along) / .12)
    ends *= _fade((across - col) / .08) * _fade((col + 1. - across) / .08)
    stroke = np.exp(-((lateral / width) ** 2)) * ends
    # Interleaved tones read as sparse salt-and-pepper hairs rather than a wash.
    tone = np.where(_hash(col + 33., row + 101.) > .48, 1., -1.)
    corner = _fade((y - 1531.) / 12.) * _fade((52. - a) / 9.)
    contrast = (1. - .55 * corner) * np.where(tone > 0., .78, .92)
    return region * stroke * tone * contrast


def _creases(x, y, z):
    a = np.abs(x)
    forehead = _fade((y - 1650.) / 7.) * _fade((1681. - y) / 8.)
    forehead *= _fade((z - 96.) / 14.) * _fade((44. - a) / 8.)
    wave = .7 * np.sin(x * .19) + .25 * np.sin(x * .43 + 1.1)
    lines = np.zeros_like(x)
    for center, weight in ((1659.5, .72), (1669.2, .48)):
        distance = y - center - wave
        broken = .36 + .64 * _fade((np.sin(.31 * x + center) + .45) / 1.35)
        lines += weight * np.exp(-((distance / 1.05) ** 2)) * broken
    # Outer, short fan lines stay lateral to the eye and below the brow.
    outer = _fade((a - 45.) / 4.) * _fade((62. - a) / 5.)
    outer *= _fade((y - 1615.) / 5.) * _fade((1637. - y) / 5.)
    outer *= _fade((z - 105.) / 12.) * _fade((139. - z) / 10.)
    fan = np.exp(-(((y - (1625. + .20 * (a - 49.))) / 1.25) ** 2))
    fan += .55 * np.exp(-(((y - (1631. + .32 * (a - 49.))) / 1.1) ** 2))
    outer_lines = outer * fan * (.42 + .58 * _fade((np.sin(.37 * x + .8) + .4) / 1.3))
    return -forehead * lines - outer_lines


def apply(p, rgb, yaw, amount):
    """Return RGB with restrained facial hairs and creases in model coordinates."""
    points = np.asarray(p, dtype=float)
    colors = np.asarray(rgb, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError("p and rgb must both have shape (N, 3)")
    strength = float(np.clip(amount, 0., 1.))
    result = colors.copy()
    if strength == 0. or not len(points):
        return result

    x, y, z = points.T
    hair = _stubble(x, y, z)
    crease = _creases(x, y, z)
    # Warm-neutral light hairs and subdued charcoal hairs; creases only darken.
    result += strength * hair[:, None] * np.array([22., 20., 18.])
    result += strength * crease[:, None] * np.array([10., 8., 6.])
    return result
