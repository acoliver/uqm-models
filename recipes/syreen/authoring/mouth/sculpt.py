"""Talana LOD1 closed lip sculpt, applied once after studio.still.combine."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

# Upper fold, just outside the contact strip. Keep both sides of the
# contact on one continuous field so they move together.
_SEAM = [3893, *range(5064, 5055, -1), 2747, *range(2170, 2179), 1007]


def _fade(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def _field(p):
    x, y, z = p.T
    sx, sy = p[_SEAM, :2].T
    u = np.clip(x, sx[0], sx[-1])
    seam = CubicSpline(sx, sy, bc_type='natural')(u)
    # Broad asymmetric arc in registered millimetres, retaining the raised right end.
    target = CubicSpline([sx[0], -16, -5, 3, 14, 25, sx[-1]],
                         [1555.3, 1554.1, 1553.76, 1553.82, 1554.55, 1555.95, 1556.45],
                         bc_type='natural')(u)
    t = y - seam
    support = (_fade((44-abs(x))/8) * _fade((z-115)/9) *
               _fade((y-1530)/6) * _fade((1575-y)/7))
    # Affine shear over each folded contact patch avoids relative slip
    # between the interleaved upper and lower triangles.
    knots = np.array([-25, -17, -9, -4, -1, 3.1, 7, 10, 15, 22, 30, 35])
    lift = np.interp(x, knots, np.interp(knots, sx, (target-seam)[_SEAM]))
    dy = lift*_fade((16-abs(t))/12)
    # Ease the inner return beneath the central fold.
    dy[5476] += 0.03
    # Two convex sections, narrowing toward the corners. Fill the central
    # upper roll continuously across the philtrum.
    width = np.exp(-((x-3)/22)**4)
    h = t/(.67+.33*width)
    upper = np.exp(-.5*((h-5.8)/3.3)**2)
    lower = np.exp(-.5*((h+8.1)/4.1)**2)
    dz = width*((2.8+.9*np.exp(-.5*((x-2)/5)**2))*upper + 3.6*lower)
    # Keep the inner contact strip at uniform depth offset.
    dz = .9 + (dz-.9)*_fade((abs(t)-.85)/3.)
    dz *= _fade((34-abs(x-3))/10)
    return support[:, None]*np.column_stack((np.zeros_like(x), dy, dz))


def correct(a):
    """Return only the replacement positions, preserving indices and UVs."""
    i = list(a['names']).index('c_head')
    bind = np.asarray(a['studio_rest_head_state'], float)
    origin = bind[:3]*10 - a['rest_joints'][i]
    delta = _field(a['rest'].astype(float) + origin)
    active = np.linalg.norm(delta, axis=1) > 1e-5
    rest, v = a['rest'].copy(), a['v'].copy()
    local = delta[active] @ Rotation.from_quat(bind[3:7]).as_matrix()
    rest[active] += delta[active]
    v[active] += Rotation.from_quat(a['studio_head_state'][3:7]).apply(local)
    return {'v': v, 'rest': rest}
