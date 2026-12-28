"""High-frequency accents in model space and registered painting space."""
import numpy as np


def edge(tex, uv, sample, image):
    """Bounded local detail without moving a catchlight or changing the iris area."""
    neighbors = sum(sample(image, uv + shift) for shift in
                    ((.85, 0), (-.85, 0), (0, .85), (0, -.85)))
    return np.clip(tex - .25*neighbors, -20., 20.)


def _ramp(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)


def whiskers(points):
    """Sparse, staggered short strokes with a lit edge along the beard flow."""
    x, y, z = points.T
    a = abs(x)
    gate = _ramp((y-1504.)/12.)*_ramp((1569.-y)/10.)
    gate *= _ramp((z-70.)/40.)*_ramp((64.-a)/16.)
    gate *= 1.-_ramp((39.-a)/9.)*_ramp((20.-abs(y-1554.))/6.)
    out = np.zeros(len(points))
    active = gate > 0
    x, y, z = points[active].T
    # Stagger the root lattice and curl the strokes under the chin.
    u = (x + .27*np.tanh(x/14.)*(y-1526.) + .12*z)/1.37
    v = (y + .15*z + .12*x)/3.5
    # Vary phase per column, then jitter the length and lateral placement
    # of each shaft. Fade at cell edges to keep neighboring strokes separate.
    u += .19*np.sin(.58*x + .26*y) + .13*np.sin(.56*y - .17*z)
    i = np.floor(u)
    v += np.mod(831.*np.sin(18.31*i), 1.) + .18*np.sin(.62*x + .19*y)
    j = np.floor(v)
    seed = np.sin(17.3*i + 43.9*j)*2319.53
    t = v-j-.5-.13*np.cos(seed*3.)
    r = u-i-.5-.21*np.sin(seed)-.46*np.sin(5.*seed)*t
    stroke = np.exp(-(t/(.275+.068*np.cos(2.7*seed)))**4)
    stroke *= _ramp((.5-abs(u-i-.5))/.1)*_ramp((.5-abs(v-j-.5))/.1)
    core = np.exp(-(r/.138)**2)
    rim = np.exp(-((r+.19)/.115)**2)
    out[active] = gate[active]*stroke*(.65+.35*np.cos(seed*2.))*(21.*rim-23.*core)
    return out
