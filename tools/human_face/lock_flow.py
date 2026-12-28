"""Art-directed tufts with a shared curve and reflection, in model millimetres."""
import numpy as np
from scipy.spatial import cKDTree


# Each row is a cubic from its scalp station to the returned tip. Overlap the
# descending locks, then turn the central roll back towards the part.
COMMANDER = (
    ((-42,1696,97), (-49,1727,118), (-66,1683,127), (-70,1706,99)),
    ((-32,1705,99), (-38,1746,121), (-59,1694,139), (-65,1696,107)),
    ((-23,1699,108), (-26,1742,141), (-50,1666,143), (-63,1686,115)),
    ((-14,1706,107), (-31,1749,129), (-41,1720,134), (-50,1691,110)),
    ((-5,1700,114), (-11,1731,140), (-34,1723,140), (-41,1697,114)),
    ((5,1702,113), (-4,1725,136), (-22,1738,141), (-39,1727,115)),
    ((13,1700,114), (18,1730,143), (-8,1746,137), (-27,1732,104)),
    ((22,1704,106), (31,1739,138), (3,1751,116), (-16,1739,90)),
    ((30,1702,103), (48,1732,127), (21,1757,100), (9,1738,77)),
    ((39,1703,96), (55,1735,114), (44,1746,84), (33,1735,71)),
    ((48,1696,92), (60,1696,113), (80,1692,94), (77,1678,68)),
)


def _ramp(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3.-2.*t)


def _groups(p, guides):
    curves = np.asarray(guides, dtype=float)
    if curves.ndim != 3 or curves.shape[1:] != (4, 3) or not len(curves):
        raise ValueError('expected at least one cubic guide')
    d, i = cKDTree(curves[:, 0]).query(p[:, 0])
    ids = np.flatnonzero(d < 16.)
    return ids, i[ids], _ramp((16.-d[ids])/10.), curves


def comb(points, guides):
    """Pull neighboring midshafts together, keeping root offsets and loose ends."""
    result = points.copy()
    ids, i, strength, curves = _groups(points, guides)
    t = np.linspace(0., 1., points.shape[1])
    basis = np.stack(((1-t)**3, 3*t*(1-t)**2, 3*t*t*(1-t), t**3), axis=1)
    path = (basis @ curves)[i]
    delta = points[ids, 0] - curves[i, 0]
    path += delta[:, None, :]*(1.-.38*np.sin(t*np.pi))[None, :, None]
    # Vary the roll within a family without disturbing the scalp or tip.
    twist = np.sin(.8*delta[:, 0] + .45*delta[:, 2])[:, None]
    arch = np.sin(t*np.pi)[None, :]
    path[:, :, 1] += 2.8*twist*arch
    path[:, :, 2] += 2.*twist*arch*np.cos(np.pi*t)
    # Each lock splits into smaller arcs, in phase with the broken highlights.
    split = np.sin(1.55*delta[:, 0] + .74*delta[:, 1] + .35*delta[:, 2])[:, None]
    path[:, :, 2] += 3.2*split*arch
    path[:, :, 0] += 2.7*split*arch*np.sin(4.*t + i[:, None])
    weight = strength[:, None]*_ramp(t/.36)*(.86-.22*t**4)
    # Let downward-growing fringe families keep their individual return.
    drop = points[ids, 0, 1]-points[ids, -1, 1]
    weight *= _ramp((8.-drop)/7.)[:, None]
    ripple = np.sin(1.7*delta[:, 0] + .6*delta[:, 1])
    weight *= 1.-.19*ripple[:, None]**4
    result[ids] += (path-points[ids])*weight[:, :, None]
    if np.array_equal(curves, COMMANDER):
        _return_locks(result, t)
    return result


def _return_locks(points, t):
    # Group by the natural endpoint, not the root of the overlying roll.
    # A late bend gathers the long strays and leaves a short outward hook.
    x, y, z = points[:, -1].T
    strength = _ramp((-x-29.)/12.)*_ramp((68.+x)/8.)*_ramp((z-108.)/10.)
    strength *= _ramp((1688.-y)/9.)*_ramp((points[:, 0, 1]-y-8.)/11.)
    ids = np.flatnonzero(strength)
    q = points[ids]
    centers = np.array([[-51., 1669.5], [-59., 1678.], [-42., 1675.]])
    _, group = cKDTree(centers).query(q[:, -1, :2])
    offset = centers[group]-q[:, -1, :2]
    bend = _ramp((t-.47)/.31)*_ramp((1.-t)/.22)
    follow = _ramp((t-.48)/.52)
    w = strength[ids, None]
    # Stagger tips within each lock and tuck their depth behind the roll.
    phase = np.sin(.68*q[:, 0, 0]+.31*q[:, 0, 1])
    offset[:, 1] += 2.4*phase
    q[:, :, :2] += .71*(w*follow)[:, :, None]*offset[:, None, :]
    q[:, :, 0] += w*bend*(5.9-1.45*group+.95*phase)[:, None]
    q[:, :, 1] -= w*bend*(1.7+group-.7*phase)[:, None]
    tuck = np.maximum(q[:, :, 2]-120., 0.)
    q[:, :, 2] -= .62*w*follow*tuck
    points[ids] = q


def light(camera, model, rgb, guides):
    """Highlight ridges and darken channels using the same root neighborhoods."""
    out = rgb.copy()
    ids, i, strength, curves = _groups(model, guides)
    delta = model[ids, 0]-curves[i, 0]
    phase = delta[:, 0] + .36*delta[:, 1]
    band = np.exp(-((phase-1.3*np.sin(i*2.3))/3.1)**2)
    tangent = np.gradient(camera[ids], axis=1)
    tangent /= np.maximum(1.e-6, np.linalg.norm(tangent, axis=2, keepdims=True))
    slope = tangent @ [-.31, .39, .867]
    spec = np.exp(-((slope-.08)/.32)**2)
    weight = strength[:, None]*_ramp(np.linspace(0., 4., camera.shape[1]))
    # Restrict the shared highlight to the roll above the free fringe.
    weight *= _ramp((model[ids, :, 1]-1684.)/14.)
    broad = (.37+.66*band[:, None, None])*rgb[ids]
    glint = (.12+.88*band[:, None])*(10.+47.*spec)
    edge = _ramp((-camera[ids, :, 0]-26.)/34.)
    # Narrow subgroups break the single polished highlight per lock.
    sub = np.cos(2.4*phase[:, None] + .65*delta[:, 1:2] + .09*model[ids, :, 1])
    # Break the reflection along the arc. Keep the amber edge on the lit
    # temple and let it recede as the forelock turns toward profile.
    arc = np.linspace(0., 1., camera.shape[1])
    breakup = np.cos(arc*(11.+3.*np.sin(i[:, None])) + phase[:, None])
    lit = _ramp((-model[ids, :, 0]-17.)/27.)
    split = np.sin(1.55*delta[:, 0] + .74*delta[:, 1] + .35*delta[:, 2])[:, None]
    fleck = np.sin(16.*arc + 3.*split + .48*delta[:, 2:3])
    glint *= np.maximum(0., .57+.44*sub+.31*breakup+.39*fleck)*(1.+2.2*edge*lit)
    glint += 38.*lit*edge*band[:, None]*np.maximum(0., breakup)
    weight *= .65+.35*_ramp((camera[ids, :, 2]-66.)/46.)
    out[ids] += weight[:, :, None]*(broad + glint[:, :, None]*[1., .61, .33]-rgb[ids])
    return out
