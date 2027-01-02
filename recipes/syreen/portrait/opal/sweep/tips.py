"""Small, non-destructive corrections for the ensemble's long hair tips."""

import numpy as np


def refine(hair):
    """Return a copy with softened nape flow and staggered, curved rear tips."""
    if 'points' not in hair or 'orange' not in hair:
        raise ValueError("hair must contain 'points' and 'orange'")
    source = np.asarray(hair['points'])
    orange = np.asarray(hair['orange'])
    if source.ndim != 3 or source.shape[2] != 3 or source.shape[1] < 8:
        raise ValueError('hair points must have shape (fibers, samples>=8, 3)')
    if orange.shape != (len(source),):
        raise ValueError('orange must contain one flag per fiber')

    result = dict(hair)
    points = source.copy()
    result['points'] = points
    u = np.linspace(0., 1., points.shape[1], dtype=points.dtype)

    # The ensemble's last twelve thousand fibers form its posterior fan. Keep
    # scalp-rooted starts fixed while blending away the sharp early fold.
    fan_start = max(0, len(points) - 12000)
    fan = np.zeros(len(points), dtype=bool)
    fan[fan_start:] = True
    p = points[fan]
    if len(p):
        original = p.copy()
        for _ in range(8):
            p[:, 1:-1] = (p[:, 1:-1] * .5 +
                          (p[:, :-2] + p[:, 2:]) * .25)
        p[:, 0] = original[:, 0]

        # Sweep the posterior ends inward with a curved easing profile. Each
        # fiber gets a distinct offset, avoiding a bristle-like shared edge.
        tail = p[:, -1, 0] < 180
        if np.any(tail):
            selected = p[tail]
            idx = np.flatnonzero(tail)
            phase = np.sin(idx * .071) * 9. + np.cos(idx * .019) * 5.
            inward = np.clip(48.0 + phase, 32.0, 64.0)
            bend = np.sin(np.linspace(0., np.pi / 2, points.shape[1])) ** 2
            selected[:, :, 0] += bend[None, :] * inward[:, None]
            selected[:, :, 1] += bend[None, :] * (phase * 1.7)[:, None]
            selected[:, :, 2] += bend[None, :] * (np.sin(idx * .037) * 11.)[:, None]
            p[tail] = selected
        points[fan] = p

    # Break the shoulder-side bob into softly curled, staggered lock groups.
    side = (points[:, -1, 0] > 500) & (points[:, -1, 1] > 36) & ~orange
    if np.any(side):
        idx = np.flatnonzero(side)
        phase = np.sin(idx * .043) * 14. + np.cos(idx * .017) * 9.
        bend = np.clip((u - .68) / .32, 0., 1.)
        bend = bend * bend * (3. - 2. * bend)
        points[side, :, 0] += bend[None, :] * (phase * .38)[:, None]
        points[side, :, 1] += bend[None, :] * (phase * .75)[:, None]
        points[side, :, 2] += bend[None, :] * phase[:, None]

    return result
