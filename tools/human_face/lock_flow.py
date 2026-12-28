"""Art-directed tufts with a shared curve and reflection, in model millimetres."""
import numpy as np
from scipy.spatial import cKDTree


# Each row is a cubic from its scalp station to the returned tip. Overlap the
# descending locks, then turn the central roll back towards the part.
COMMANDER = (
    ((-42,1696,97), (-55,1730,123), (-63,1699,136), (-75,1707,122)),
    ((-32,1705,99), (-34,1750,125), (-56,1696,142), (-74,1712,128)),
    ((-23,1699,108), (-27,1746,146), (-44,1677,145), (-69,1694,133)),
    ((-14,1706,107), (-26,1743,137), (-42,1711,141), (-53,1705,121)),
    ((-5,1700,114), (-12,1733,148), (-32,1717,145), (-48,1704,124)),
    ((5,1702,113), (-9,1726,140), (-24,1734,144), (-43,1719,118)),
    ((13,1700,114), (18,1730,143), (-8,1746,137), (-27,1732,104)),
    ((22,1704,106), (31,1739,138), (3,1751,116), (-16,1739,90)),
    ((30,1702,103), (48,1732,127), (21,1757,100), (9,1738,77)),
    ((39,1703,96), (55,1735,114), (44,1746,84), (33,1735,71)),
    ((48,1696,92), (63,1720,99), (74,1703,72), (66,1685,53)),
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
    weight = strength[:, None]*_ramp(t/.36)*(.91-.19*t**4)
    # Let downward-growing fringe families keep their individual return.
    drop = points[ids, 0, 1]-points[ids, -1, 1]
    weight *= _ramp((8.-drop)/7.)[:, None]
    ripple = np.sin(1.7*delta[:, 0] + .6*delta[:, 1])
    weight *= 1.-.19*ripple[:, None]**4
    result[ids] += (path-points[ids])*weight[:, :, None]
    return result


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
    glint *= (.87+.41*sub)*(1.+1.4*edge)
    out[ids] += weight[:, :, None]*(broad + glint[:, :, None]*[1., .61, .33]-rgb[ids])
    return out
