"""Model-space chin relief for a registered portrait, in millimetres."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Form:
    mound_mm: float = 0.
    cleft_mm: float = 0.
    taper_mm: float = 0.
    center_y: float = 1523.
    half_spacing: float = 8.

    def __post_init__(self):
        if not (0 <= self.mound_mm <= 1.5 and 0 <= self.cleft_mm <= 1.2
                and 0 <= self.taper_mm <= 1.5 and 5 <= self.half_spacing <= 12
                and 1518 <= self.center_y <= 1527):
            raise ValueError('Chin relief outside the fitted lower face')


COMMANDER = Form(1.19, 1.03, 1.08)


def _smooth(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)


def _bell(t):
    return np.exp(-t*t)


def _fields(p, form):
    x, y, z = p.T
    v = y - form.center_y
    gate = _smooth((z-105)/22)*_smooth((38-abs(x))/10)
    gate *= _smooth((y-1504)/10)*_smooth((1541-y)/7)
    # The two lobes share an upper arc below the labiomental fold.
    pair = sum(_bell((x-sign*form.half_spacing)/8.) for sign in (-1, 1))
    lobes = pair*_bell((v+.012*x*x)/10.)
    hollow = _bell(x/3.9)*_bell(v/6.3)
    # Bring the outer plane inward as the pad rolls underneath the jaw.
    flank = _bell((abs(x)-22.-.32*v)/9.)*_bell((v+2.)/12.)
    relief = form.mound_mm*lobes - form.cleft_mm*hollow - form.taper_mm*flank
    return gate*relief, gate*form.cleft_mm*hollow


def height(p, form):
    return _fields(p, form)[0]


def relief(p, normals, yaw, form):
    """Perturb camera normals by a tangent gradient; preserve the locked mesh."""
    x, y, z = p.T
    active = (abs(x) < 38) & (y > 1504) & (y < 1541) & (z > 105)
    shade = np.ones(len(p))
    if not active.any() or form == Form():
        return normals, shade
    q = p[active]
    step = .1
    slope = np.column_stack([(height(q+h, form)-height(q-h, form))/(2*step)
                             for h in np.eye(3)*step])
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    slope = slope @ [[c, 0, -s], [0, 1, 0], [s, 0, c]]
    n = normals[active]
    tilted = n - slope + n*np.sum(n*slope, axis=1, keepdims=True)
    result = normals.copy()
    result[active] = tilted/np.linalg.norm(tilted, axis=1, keepdims=True).clip(1e-9)
    shade[active] -= .26*_fields(q, form)[1]
    return result, shade
