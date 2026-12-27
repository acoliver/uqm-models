"""Bilateral auricle relief in the registered world-space millimetre frame."""

import numpy as np


def _smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _gauss(value, radius):
    return np.exp(-np.square(value / radius))


def _features(vertices):
    x, y, z = np.asarray(vertices, dtype=np.float64).T
    side = np.abs(x)
    u = (y - 1608.0) / 20.0
    w = (z - 18.0) / 18.0
    radial = np.sqrt(np.square(u) + np.square(w))
    support = 0.90 * _gauss(u, 1.12) * _gauss(w, 1.10)
    bowl = -1.75 * _gauss(u, 0.46) * _gauss(w, 0.43)
    rim_width = 0.13 + 0.025 * _smooth((u + 0.15) / 0.9)
    helix = 2.55 * _gauss(radial - 0.88, rim_width)
    helix *= _smooth((1.10 - radial) / 0.20)
    helix *= 1.0 - 0.28 * _smooth((-u - 0.52) / 0.50)
    stem = 2.20 * _gauss(w - (0.02 + 0.08 * u), 0.085) * _gauss(u + 0.04, 0.62)
    fork = _smooth((u - 0.02) / 0.28)
    branch_a = 1.85 * _gauss(w - (0.28 - 0.65 * (u - 0.05)), 0.080)
    branch_a *= _gauss(u - 0.39, 0.37) * fork
    branch_b = 1.75 * _gauss(w - (-0.26 + 0.30 * (u - 0.05)), 0.080)
    branch_b *= _gauss(u - 0.42, 0.36) * fork
    tragus = 1.85 * _gauss(u + 0.40, 0.18) * _gauss(w - 0.78, 0.16)
    lobe = 1.55 * _gauss(u + 0.94, 0.27) * _gauss(w + 0.02, 0.37)
    notch = -1.05 * _gauss(u + 0.91, 0.13) * _gauss(w - 0.70, 0.15)
    relief = support + bowl + helix + stem + branch_a + branch_b + tragus + lobe + notch
    gate = _smooth((side - 61.0) / 7.0) * _smooth((91.0 - side) / 7.0)
    gate *= _smooth((y - 1572.0) / 8.0) * _smooth((1643.0 - y) / 8.0)
    gate *= _smooth((z + 22.0) / 8.0) * _smooth((58.0 - z) / 9.0)
    return side, u, w, relief, gate


def field(vertices):
    """Return active vertices and smooth auricle displacements for world-mm points."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("vertices must be a finite array with shape (N, 3)")
    side, u, w, relief, gate = _features(vertices)
    x = vertices[:, 0]
    displacement = np.zeros_like(vertices)
    roll = _smooth((side - 77.0) / 7.0) * (2.25 + 1.7 * _gauss(u + 1.1, 0.51))
    displacement[:, 0] = np.sign(x) * (
        relief - roll - 0.85 * _gauss(side - 68.0, 5.0) * _gauss(w - 0.38, 0.41) * _gauss(u, 0.5)
    ) * gate
    displacement[:, 1] = -0.48 * u * np.maximum(relief, 0.0) * gate / 20.0
    displacement[:, 2] = 0.36 * w * np.maximum(relief, 0.0) * gate / 18.0
    active = (side > 61.0) & (side < 91.0) & (vertices[:, 1] > 1572.0) & (vertices[:, 1] < 1643.0)
    active &= (vertices[:, 2] > -22.0) & (vertices[:, 2] < 58.0) & (gate > 1e-5)
    displacement[~active] = 0.0
    return active, displacement


def _fold(y, z):
    # Intrinsic chart in mm. Ridge centre lines follow the curved antihelix
    # and diverge above the cymba. A second narrow ridge rolls into the tragus.
    h = y - 1608
    t = np.clip(h, -16, 18)
    trunk = 12.4 + .035 * (t - 2)**2
    upper = 13.5 + .23 * t
    lower = 13 + 1.15 * t
    fork = _smooth((h - 1) / 6)
    stem = _gauss(z - trunk, 3.1) * _smooth((h + 17) / 9)
    arms = _gauss(z - upper, 2.6) * _gauss(h - 10, 11)
    arms += .92 * _gauss(z - lower, 2.7) * _gauss(h - 8, 7)
    cartilage = (1 - fork) * stem + fork * arms
    notch = _gauss(z - 23, 5.8) * _gauss(h + 4, 6.8)
    lip = _gauss(z - 32 - .35*h, 3.2) * _gauss(h + 4, 5.1)
    helix = _gauss(np.hypot((z-21+.25*h)/16,(h-3)/22)-.87,.13)
    return 1.65 * cartilage + 1.75 * lip + 1.1 * helix - 1.6 * notch


def shade(p, n, rgb):
    """Sub-triangle cartilage relief, illuminated on the same surface in every view."""
    out = np.asarray(rgb, dtype=float).copy()
    x, y, z = np.asarray(p).T
    active = (abs(x)>62)&(abs(x)<91)&(y>1575)&(y<1640)&(z>-5)&(z<45)
    if not np.any(active):
        return out
    a,y,z = abs(x[active]),y[active],z[active]
    region = _smooth((a-62)/6)*_smooth((91-a)/5)
    region *= _smooth((y-1575)/10)*_smooth((1640-y)/11)
    region *= _smooth((z+5)/9)*_smooth((45-z)/11)
    relief = _fold(y,z)
    gy = (_fold(y+.4,z)-_fold(y-.4,z))/.8
    gz = (_fold(y,z+.4)-_fold(y,z-.4))/.8
    incidence = (.56*gz - .76*gy)/np.sqrt(1+gy**2+gz**2)
    facing = .78+.22*np.abs(n[active,2])
    reflectance = 13.8*relief+63*incidence
    out[active] += (region*facing*reflectance)[:,None]*[1,.74,.53]
    out[active] = np.minimum(out[active], 252.0)
    return np.clip(out,0,255)
