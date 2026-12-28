"""Registered eye color and soft fill for a warm, side-lit portrait."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Light:
    rim: float = 0.
    fill: float = 0.
    gaze: float = 0.

    def __post_init__(self):
        if not all(0. <= v <= 1. for v in (self.rim, self.fill, self.gaze)):
            raise ValueError('light strengths must lie in [0, 1]')


COMMANDER = Light(1., 1., 1.)


def _fade(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3.-2.*t)


def apply(p, normal, yaw, visible, rgb, light):
    """Adjust the lit RGB response (0..255) before clipping. Coordinates in mm."""
    x, y, z = p.T
    a = abs(x)
    out = rgb.astype(float, copy=True)
    face = visible*_fade((z-65.)/35.)*_fade((72.-abs(y-1616.))/20.)
    face *= _fade((70.-a)/10.)*_fade((74.-abs(yaw))/31.)
    if not np.any(face):
        return out
    side = _fade((x+12.)/24.)
    orbit = _fade((a-11.)/11.)*_fade((54.-a)/12.)
    # Measure the rim separately from the tear trough. The outer canthus
    # rises slightly above the central rim on this registered surface.
    h = y-1619.2-.013*(a-32.)**2
    rim = face*orbit*_fade((h+6.5)/5.)*_fade((3.5-h)/2.7)
    excess = _fade((rgb[:, 0]-rgb[:, 1]-7.)/29.)
    weight = light.rim*rim*excess*(.78+.32*side)
    out += weight[:, None]*[-15., 0., 5.]

    # A broad return illuminates the recessed planes without flattening
    # little variations in the lit skin or filling the eye aperture.
    facing = .62+.38*np.clip(normal[:, 2], 0., 1.)
    shade = _fade((123.-rgb[:, 1])/75.)
    malar = orbit*_fade((y-1580.)/21.)*_fade((1620.-y)/6.)
    bridge = _fade((22.-a)/11.)*_fade((y-1566.)/10.)*_fade((1630.-y)/23.)
    key = face*light.fill*facing
    out += (key*shade*(malar+.95*bridge))[:, None]*[16., 14., 10.]
    # Return light under the lid independently of the rim pigment.
    fold = orbit*_fade((y-1608.)/8.)*_fade((1622.-y)/2.8)
    bounce = key*fold*(.67+.57*side)*(.65+.35*shade)
    out += bounce[:, None]*[16., 15., 12.]
    hot = _fade((rgb[:, 0]-162.)/54.)
    out -= (key*hot*(bridge+.55*malar))[:, None]*[22., 9., 4.]
    edge = _fade((-x-42.)/18.)*_fade((1653.-y)/23.)
    grazing = _fade((-normal[:, 0]-.46)/.48)
    out += (key*edge)[:, None]*[-15., 5., 6.]
    out += (key*edge*grazing)[:, None]*[39., 18., 5.]
    brow = orbit*_fade((y-1630.)/7.)*_fade((1655.-y)/10.)
    out += (key*brow*shade)[:, None]*[10., 8., 6.]

    # Preserve highlights and the pupil. Cool existing midtone iris pigment
    # only, avoiding a second reflection or a ring painted across the lid.
    iris = _fade((6.7-abs(a-32.))/2.)*_fade((4.7-abs(y-1625.))/2.)
    iris *= _fade((rgb[:, 1]-24.)/36.)*_fade((145.-rgb[:, 1])/50.)
    iris *= _fade((41.-rgb[:, 0]+rgb[:, 1])/24.)
    out += (face*light.gaze*iris)[:, None]*[-5., 8., 13.]
    return out
