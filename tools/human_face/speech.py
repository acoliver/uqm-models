"""Coarticulated, bounded speech gestures on the recording clock."""

import numpy as np


# Aperture, rounding, spread, tongue tip, labiodental contact.
_TARGETS = {
    'AA AE AW AY': (.97, .04, .42, .06, 0),
    'AH EH EY': (.68, .02, .54, .18, 0),
    'AO OW OY': (.72, .83, 0, .09, 0),
    'UW UH W': (.38, 1, 0, .06, 0),
    'IY IH Y': (.35, 0, .93, .21, 0),
    'ER R': (.44, .48, .02, .42, 0),
    'L D T N': (.32, 0, .34, .96, 0),
    'S Z': (.16, 0, .64, .63, 0),
    'TH DH': (.27, 0, .21, .88, 0),
    'SH CH JH ZH': (.25, .55, 0, .6, 0),
    'F V': (.19, 0, .21, .12, 1),
    'P B M SIL SP SPN': (0, 0, 0, 0, 0),
}
_POSE = {key: value for keys, value in _TARGETS.items() for key in keys.split()}


def gestures(phones, effort, fps=24, *, bridge_gaps=False):
    """Sample (ARPAbet, start, end) seconds with normalized per-frame effort.

    Average targets over adjacent phones with 25 ms anticipation. A short
    bilabial still gets a complete seal on the nearest frame. No resampling
    of the audio is involved. With bridge_gaps, sustained effort outside
    the alignment drives a small jaw opening without guessing tongue shape.
    """
    effort = np.asarray(effort, dtype=float)
    if effort.ndim != 1 or not np.isfinite(effort).all() or not 0 < fps < np.inf:
        raise ValueError('expected finite frame effort and positive frame rate')
    if not np.isfinite([(a, b) for _, a, b in phones]).all() or any(
            a < 0 or a >= b for _, a, b in phones):
        raise ValueError('invalid phone interval')
    time = np.arange(len(effort)) / fps + .025
    weights = np.zeros(len(time))
    seal = np.zeros(len(time))
    out = np.zeros((len(time), 5))
    if bridge_gaps:
        uncovered = effort > .2
    for phone, a, b in phones:
        i, j = np.searchsorted(time, [a - .14, b + .14])
        t = time[i:j]
        if bridge_gaps:
            uncovered[i:j] &= (t < a - .04) | (t > b + .04)
        center = (a + b) * .5
        distance = np.maximum(0, np.abs(t - center) - .25 * (b - a))
        weight = np.exp(-.5 * (distance / .036) ** 2)
        pose = _POSE.get(phone, (.4, .03, .15, .29, 0))
        out[i:j] += weight[:, None] * pose
        weights[i:j] += weight
        if phone in ('P', 'B', 'M'):
            hold = max(.5 / fps, (b - a) * .34)
            contact = np.clip(1 - (np.abs(t - center) - hold) / .04, 0, 1)
            seal[i:j] = np.maximum(seal[i:j], contact)
    out /= np.maximum(.25, weights[:, None])
    power = np.clip(effort, 0, 1)
    out *= np.minimum(1., 5 * power[:, None])
    out[:, 0] *= (.65 + .35 * power) * (1 - seal)
    out[:, 1:3] *= 1 - .7 * seal[:, None]
    if bridge_gaps:
        edges = np.flatnonzero(np.diff(np.r_[False, uncovered, False]))
        for start, stop in edges.reshape(-1, 2):
            if stop - start < max(3, .16 * fps):
                continue
            # Ease both boundaries and preserve any stronger adjacent vowel.
            steps = np.arange(1, stop - start + 1)
            ramp = np.minimum(1., np.minimum(steps, steps[::-1]) / (.1 * fps))
            jaw = .36 * power[start:stop] * ramp * (1 - seal[start:stop])
            out[start:stop, 0] = np.maximum(out[start:stop, 0], jaw)
    return np.clip(out, 0, 1)
