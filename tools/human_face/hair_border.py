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
    rearward = 5.8 + 1.35 * np.sin(phase) + .65 * np.sin(.13 * roots[:, 1] - .21 * root_z)
    end_z = root_z - rearward
    local_rim = np.broadcast_to(rim_height(end_z), (count,))
    # The steep descent behind the helix describes the ear, not the haircut.
    # Bound only the height sample to keep separate rearward tangents.
    profile_z = np.linspace(-5., 46., 103)
    rim_profile = np.broadcast_to(np.asarray(rim_height(profile_z)), profile_z.shape)
    if not np.isfinite(local_rim).all() or not np.isfinite(rim_profile).all():
        raise ValueError("nonfinite ear height")
    peak_index = int(np.argmax(rim_profile))
    rim_peak = float(rim_profile[peak_index])
    arch_floor = float(np.min(rim_profile[np.abs(profile_z - profile_z[peak_index]) <= 30.0]))
    rim_floor = rim_peak - (6.0 / 30.0) * (rim_peak - arch_floor)
    rim_depth = local_rim - rim_floor
    bounded_rim = rim_floor + _smooth(rim_depth / 2.0) * rim_depth
    end_height = (bounded_rim + 4.3 + 1.4*np.sin(phase*1.7)
                  + .6*np.sin(phase*.61 + .35*np.sin(phase)))
    end = np.column_stack((side[:,0]*(77.5+1.7*np.sin(phase)),
                           end_height, end_z))
    guide = roots[:,None] + (end-roots)[:,None]*t[:,:,None]
    guide[:,:,0] += side * np.sin(np.pi*t)*3
    guide_weight = band[:,None] * _smooth((t-.04)*3)
    paths += guide_weight[:,:,None] * (guide-paths)
    if "width" in bundle:
        redirected = np.clip(rearward / 8.0, 0.0, 1.0)
        bundle["width"] *= 1.0 - .12 * band * redirected

    # Give the low occipital border a central point following the neck.
    nape = _smooth((-root_z-42)/15)*_smooth((46-np.abs(roots[:,0]))/40)
    nape *= _smooth((1615-roots[:,1])/36)
    nape_phase = .13 * roots[:, 0] + .11 * roots[:, 1] + .19 * root_z
    lower_fade = 1. - .25*_smooth((t-.7)/.3)
    taper = nape[:,None] * (4.2+1.5*np.sin(nape_phase))[:,None] * t**2 * lower_fade
    nape_tip = nape[:,None] * _smooth((t-.08)/.3) * (1. - .55*_smooth((t-.7)/.3))
    paths[:,:,1] -= taper
    paths[:,:,2] += .32*taper
    # Follow the rear wave in staggered, overlapping locks rather than ending
    # every strand on the same horizontal line.
    nape_sweep = (1.15*np.sin(nape_phase[:,None] + 2.8*t)
                  + .45*np.sin((.21*roots[:, 0] - .17*roots[:, 1])[:,None] + 3.7*t))
    paths[:,:,0] += nape_tip * nape_sweep
    paths[:,:,2] += nape_tip * (.38*np.sin(nape_phase[:,None] + 3.2*t))
    # Carry the crown's oblique flow through the short rear section. Curve
    # around the skull rather than pushing tips through its lateral surface.
    x, y, z = roots.T
    rear = _smooth((-z-37.)/20.) * _smooth((60.-abs(x))/24.)
    rear *= _smooth((y-1565.)/28.) * _smooth((1645.-y)/26.)
    active = rear > 0.
    phase = .18*x[active,None] + .115*(y[active,None]-1600.) + .6*np.sin(.24*z[active,None])
    arc = rear[active,None]*_smooth((t-.06)/.94)
    sweep = arc*(-4.4 + 2.6*np.sin(phase + 2.1*t) + .85*np.sin(1.8*phase - 2.5*t))
    angle = sweep/70.
    px, _, pz = paths[active].transpose(2,0,1)
    paths[active,:,0] = px*np.cos(angle) - pz*np.sin(angle)
    paths[active,:,2] = pz*np.cos(angle) + px*np.sin(angle) - .85*arc
    if 'width' in bundle:
        bundle['width'] *= 1. - .18*nape + .30*rear

    # Feed the preauricular strip from the temple. Shorten the lowest hairs
    # while turning the upper ones down, avoiding a detached diagonal patch.
    edge = _smooth((abs(x)-60.)/6.) * _smooth((75.-abs(x))/5.)
    edge *= _smooth((z-42.)/7.) * _smooth((69.-z)/9.)
    edge *= _smooth((y-1587.)/9.) * _smooth((1657.-y)/11.)
    progress = _smooth((y-1596.)/46.)
    phase = .23*y + .41*z + .17*x
    descent = 6. + 8.*progress + 1.4*np.sin(phase)
    back = 1. + 5.*progress + np.sin(.39*z - .21*y)
    stroke = roots[:,None] + np.stack((side*(.9 + .35*np.sin(phase)[:,None])*t,
                                      -descent[:,None]*t, -back[:,None]*t),axis=2)
    stroke[:,:,0] += side*1.2*np.sin(np.pi*t)
    pull = edge[:,None]*_smooth((t-.06)/.5)
    paths += pull[:,:,None]*(stroke-paths)
    if 'width' in bundle:
        upper_taper = (_smooth((np.abs(x)-60.)/6.) * _smooth((75.-np.abs(x))/5.)
                       * _smooth((z-42.)/7.) * _smooth((69.-z)/9.)
                       * _smooth((y-1625.)/20.) * _smooth((1675.-y)/18.))
        bundle['width'] *= 1. + edge*(.47 - .58*progress) - .42*upper_taper

    # Stagger the temple tips as they meet the front roll.
    temple = _smooth((abs(x)-43.)/10.) * _smooth((73.-abs(x))/10.)
    temple *= _smooth((y-1648.)/20.) * _smooth((1730.-y)/14.)
    temple *= _smooth((z-27.)/13.) * _smooth((123.-z)/18.)
    start = _smooth((t-.12)/.36)
    paths[:,:,0] += side*(1.6*temple)[:,None]*start
    paths[:,:,1] -= (temple*(2.9+1.1*np.sin(phase)))[:,None]*start
    if 'width' in bundle:
        bundle['width'] *= 1. - .16*temple

    # Neighbouring front roots turn together. Vary the phase across the
    # hairline and along each lock, with a gentler return on the short side.
    fringe = (_smooth((z - 48) / 16) * _smooth((52 - np.abs(x)) / 19)
              * _smooth((y - 1632) / 18) * _smooth((1732 - y) / 38))[:, None]
    phase = (.31 * x + .19 * z + .12 * y + .72 * np.sin(.24 * x - .16 * z))[:, None]
    # Preserve the integrated guide's lateral reach. The terminal fan
    # varies by root location, with no common endpoint or tangent break.
    bend = fringe * _smooth((t - .08) / .65)
    arch = np.sin(np.pi * t)
    fan = _smooth((t - .58) / .42)
    broad = np.cos(phase + 4.2*t)
    fine = np.sin((.75*x - .38*z)[:, None] + 2.3*t)
    paths[:, :, 0] += bend * (6.5*broad + 2.*fine - 2.*fan)
    paths[:, :, 1] += bend * (4.9*np.sin(phase + 2.8*t) + 1.4*fine + 2.*arch)
    paths[:, :, 2] += bend * (2.5 + 2.4*np.cos(phase + 3.8*t))

    # Retain the groom's established hard silhouette limits through later
    # resampling and collision filtering.
    paths[:, :, 0] = np.clip(paths[:, :, 0], -84.3, 84.3)
    paths[:, :, 1] = np.minimum(paths[:, :, 1], 1750.8)
    paths[:, :, 2] = np.clip(paths[:, :, 2], -79.6, 143.8)
    paths[:, 0] = roots
    bundle["points"] = paths.astype(points.dtype, copy=False)
    return None
