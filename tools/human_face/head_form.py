"""Symmetric human portrait controls in interocular units, independent of topology."""
from dataclasses import astuple, dataclass

import numpy as np


@dataclass(frozen=True)
class Shape:
    """Signed control strengths. Positive is wider, higher or farther forward."""

    cheek_width: float = 0.
    cheek_depth: float = 0.
    cheek_hollow: float = 0.
    jaw_width: float = 0.
    jaw_lift: float = 0.
    chin_lift: float = 0.
    chin_width: float = 0.
    chin_depth: float = 0.
    neck_width: float = 0.
    throat_depth: float = 0.
    brow_depth: float = 0.
    nose_depth: float = 0.

    def __post_init__(self):
        values = np.asarray(astuple(self), dtype=float)
        if not np.all(np.isfinite(values)) or np.max(abs(values)) > .35:
            raise ValueError('shape controls must be finite and within ±0.35 eye spacings')


def _ramp(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _bell(t):
    return np.exp(-t*t)


@dataclass(frozen=True)
class HeadFrame:
    origin: np.ndarray
    axes: np.ndarray
    spacing: float

    @classmethod
    def from_landmarks(cls, right_eye, left_eye, crown):
        """Anatomical eye centers and a crown point above their midpoint. Right-handed."""
        points = np.asarray([right_eye, left_eye, crown], dtype=float)
        if points.shape != (3, 3) or not np.isfinite(points).all():
            raise ValueError('three finite XYZ landmarks required')
        r, l, up = points
        o = (l + r) / 2
        spacing = np.linalg.norm(l-r)
        front = np.cross(l-r, up-o)
        if spacing <= 0 or np.linalg.norm(front) <= spacing**2 * .05:
            raise ValueError('eye and crown landmarks must span a plane')
        x = (l-r) / spacing
        z = front / np.linalg.norm(front)
        return cls(o, np.stack((x, np.cross(z, x), z)), spacing)

    def apply(self, vertices, shape: Shape, *, influence=None):
        """Return a fresh surface. Apply once to the unmodified subject for each trial."""
        v = np.asarray(vertices, dtype=float)
        if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
            raise ValueError('expected finite N by 3 points')
        x, y, z = ((v-self.origin) @ self.axes.T / self.spacing).T
        a = abs(x)
        # Compact support prevents a neutral arm, shoulder or chest from following the jaw.
        support = (_ramp((y+3.44)/1.00) * _ramp((.85-y)/.42) *
                   _ramp((1.75-a)/.63) * _ramp((z+2.1)/.85) * _ramp((1.6-z)/.53))
        cheek = _bell((y+.40)/.52) * _ramp((z+1.5)/1.12)
        jaw = _bell((y+1.38)/.75) * _ramp((z+1.52)/.9)
        neck = _bell((y+2.22)/.64) * _ramp((.21-z)/.84)
        chin = _bell((y+2.01)/.52) * _ramp((z+.77)/1.06)
        hollow = _bell((a-.83)/.37) * _bell((y+.89)/.42) * _ramp((z+.58)/.70)
        side = np.tanh(x*2) * _ramp((a-.24)/.62)
        dx = side * (shape.cheek_width*cheek + shape.jaw_width*jaw + shape.neck_width*neck)
        dx += shape.chin_width * chin * np.tanh(3*x) * _bell(a/.78)
        under = _bell((y+2.01)/np.where(y < -2.01, .94, .55)) * _ramp((z+1.38)/1.57)
        dy = shape.jaw_lift * jaw * _ramp((a-.24)/.69) + shape.chin_lift * under * _bell(a/1.30)
        dz = shape.throat_depth * neck * _bell((z+.35)/.71) * _bell(a/.86)
        dz += shape.chin_depth * chin * _bell(a/.64)
        dz += shape.cheek_depth * cheek * _bell((a-.72)/.33) - shape.cheek_hollow*hollow
        dz += shape.brow_depth * _bell((y-.30)/.18) * _bell((a-.51)/.50) * _ramp((z-.1)/.32)
        dz += shape.nose_depth * _bell((y+.48)/.43) * _bell(x/.25) * _ramp((z-.25)/.46)
        delta = np.column_stack((dx, dy, dz)) * (self.spacing*support[:, None])
        if influence is not None:
            weights = np.asarray(influence, dtype=float)
            if weights.shape != (len(v),) or not np.all((weights >= 0) & (weights <= 1)):
                raise ValueError("expected one weight in [0,1] per point")
            delta *= weights[:, None]
        return v + delta @ self.axes


def transition_weights(rest, movable, width):
    """Freeze the anatomical boundary on the rest mesh, then reuse it across poses."""
    from scipy.spatial import cKDTree

    points = np.asarray(rest, dtype=float)
    mask = np.asarray(movable)
    if mask.dtype != bool or mask.shape != (len(points),) or not 0 < width < np.inf:
        raise ValueError('expected a boolean region and a positive transition distance')
    if mask.all() or not mask.any():
        raise ValueError('a transition needs both movable and locked vertices')
    distances = cKDTree(points[~mask]).query(points)[0]
    return np.minimum(1, distances / width)
