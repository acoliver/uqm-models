"""Shape the exposed ear, nape, and front hair borders in-place."""

import numpy as np


def _smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def flow(bundle, rim_height):
    """Apply border flow to one strand bundle without changing its roots.

    ``rim_height(z)`` returns the top-of-ear height in millimetres for a
    world-space depth ``z`` coordinate. Strand paths and existing metadata
    are retained; callers can continue with resampling and final collision
    filtering.
    """
    points = bundle["points"]
    if points.ndim != 3 or points.shape[2] != 3 or points.shape[1] < 3:
        raise ValueError("bundle points must have shape (strands, samples, 3)")
    if not callable(rim_height):
        raise TypeError("rim_height must be callable")
    if not len(points):
        return None

    original_roots = points[:, 0].copy()
    paths = points.astype(np.float64, copy=True)
    roots = original_roots.astype(np.float64)
    count, samples, _ = paths.shape
    t = np.linspace(0.0, 1.0, samples)[None, :]
    side = np.sign(roots[:, 0])[:, None]
    root_z = roots[:, 2]

    # Short, oblique ear locks span the exposed strip above the auricle. Their
    # exterior bias keeps the strands visible against the gap rather than
    # pulling them inward across the pinna.
    ear_root = (_smooth((np.abs(roots[:, 0]) - 48.0) / 13.0)
                * _smooth((86.0 - np.abs(roots[:, 0])) / 7.0)
                * _smooth((root_z + 5.0) / 8.0)
                * _smooth((46.0 - root_z) / 9.0))
    # Select a band of existing scalp roots. Guide the ends down and back
    # along the upper arc, leaving both the root and initial tangent intact.
    band = ear_root * _smooth((roots[:, 1]-1639)/8) * _smooth((1672-roots[:, 1])/17)
    phase = .27 * root_z + .09 * roots[:, 1]
    fall = _smooth((t-.08)/.92)
    end_z = root_z - 8 + 3*np.sin(phase)
    rim = np.broadcast_to(rim_height(np.clip(end_z, 7, 29)), (count,))
    if not np.isfinite(rim).all():
        raise ValueError("nonfinite ear height")
    end = np.column_stack((side[:,0]*(77.5+1.2*np.sin(phase)),
                           rim+2.2+1.75*np.sin(phase*1.7), end_z))
    guide = roots[:,None] + (end-roots)[:,None]*fall[:,:,None]
    guide[:,:,0] += side * np.sin(np.pi*t)*3
    paths += band[:,None,None] * _smooth(t*3)[:,:,None] * (guide-paths)

    # Give the low occipital border a central point following the neck.
    nape = _smooth((-root_z-42)/15)*_smooth((46-np.abs(roots[:,0]))/40)
    nape *= _smooth((1615-roots[:,1])/36)
    taper = nape[:,None] * (4.2+1.5*np.sin(roots[:,0]*.19+root_z*.08))[:,None] * t**2
    paths[:,:,1] -= taper
    paths[:,:,2] += .32*taper

    # Neighbouring front roots turn together. Vary the phase across the
    # hairline and along each lock, with a gentler return on the short side.
    x, y, z = roots.T
    fringe = (_smooth((z - 58) / 20) * _smooth((52 - np.abs(x)) / 19)
              * _smooth((y - 1632) / 18) * _smooth((1732 - y) / 38))[:, None]
    phase = (.41 * x + .22 * z + .15 * y + .84 * np.sin(.26*x-.18*z))[:, None]
    strand = .35 * np.sin((2.7*x + 1.95*z)[:, None])
    phase += strand
    bend = fringe * _smooth((t-.06)/.7)
    crest = np.sin(phase + 5.1*t)
    fan = np.cos(phase - .7) * _smooth((t-.48)/.52)
    paths[:,:,0] += bend * (4.8*crest + 4.5*fan + 1.5*strand)
    paths[:,:,1] += bend * (4.4*np.cos(phase + 4*t) - 3.6*fan + strand)
    paths[:,:,2] += bend * (2.8*np.sin(phase + 3.8*t) + 2.5)

    # Retain the groom's established hard silhouette limits through later
    # resampling and collision filtering.
    paths[:, :, 0] = np.clip(paths[:, :, 0], -84.3, 84.3)
    paths[:, :, 1] = np.minimum(paths[:, :, 1], 1750.8)
    paths[:, :, 2] = np.clip(paths[:, :, 2], -79.6, 143.8)
    paths[:, 0] = roots
    bundle["points"] = paths.astype(points.dtype, copy=False)
    return None
