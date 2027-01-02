"""Extend the ensemble groom with dense, rear-rooted nape and back strands."""
from __future__ import annotations

import numpy as np

from opal import recovery as r


def extend(hair: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return a copied groom with 12,000 strands rooted only on the rear scalp."""
    required = {'points', 'scalp_ids', 'orange', 'shade'}
    if set(hair) != required:
        raise ValueError(f'groom keys must be {sorted(required)}')
    points = np.asarray(hair['points'])
    scalp_ids = np.asarray(hair['scalp_ids'])
    orange = np.asarray(hair['orange'])
    shade = np.asarray(hair['shade'])
    if (points.ndim != 3 or points.shape[2] != 3 or
            scalp_ids.shape != (len(points),) or orange.shape != (len(points),) or
            shade.shape != (len(points),) or not np.isfinite(points).all()):
        raise ValueError('groom arrays have incompatible shapes or non-finite points')

    body = r.s.model()['v'].astype(np.float64)
    head_ids = r.s.still.head()['ids']
    head = body[head_ids]
    valid = (head[:, 1] > 275.) & (head[:, 2] < 66.)
    rear_ids = head_ids[valid]
    roots = body[rear_ids]
    if len(roots) != 60:
        raise ValueError(f'expected 60 rear-scalp vertices, found {len(roots)}')

    count = 12000
    samples = points.shape[1]
    per_root = np.arange(count) % len(roots)
    root = roots[per_root]
    rng = np.random.default_rng(61229)
    phase = rng.uniform(0., 2*np.pi, count)
    layer = (np.arange(count) // len(roots)) % 200
    side = rng.choice((-1., 1.), count)
    spread = (layer - 99.5) / 99.5

    # Each strand clears the posterior scalp before joining a broad layered
    # guide over the back of the head, nape, shoulders, and reclining hip.
    guide_x = rng.uniform(390., 565., count)
    guides = np.stack((
        root,
        np.column_stack((root[:, 0] + rng.uniform(-5., 5., count),
                         np.full(count, 300.), np.full(count, -30.))),
        np.column_stack((guide_x, np.full(count, 230.), np.full(count, -50.))),
        np.column_stack((np.full(count, 395.), np.full(count, 145.), np.full(count, -72.))),
        np.column_stack((np.full(count, 310.), np.full(count, 119.), np.full(count, -95.))),
        np.column_stack((np.full(count, 205.), np.full(count, 121.), np.full(count, -130.))),
        np.column_stack((np.full(count, 125.), np.full(count, 100.), np.full(count, -160.))),
        np.column_stack((np.zeros(count), np.full(count, 50.), np.full(count, -140.))),
    ), axis=1)
    u = np.linspace(0., 1., samples)
    scaled = u * (guides.shape[1] - 1)
    segment = np.minimum(scaled.astype(np.int64), guides.shape[1] - 2)
    t = (scaled - segment)[None, :, None]
    a = guides[:, segment, :]
    b = guides[:, segment + 1, :]
    eased = t * t * (3. - 2. * t)
    strands = a * (1. - eased) + b * eased

    envelope = np.sin(np.pi * u)[None, :, None]
    wave = (np.sin(2*np.pi*u[None, :, None]*2.3 + phase[:, None, None])
            + .34*np.sin(2*np.pi*u[None, :, None]*4.1 + phase[:, None, None]*.61))
    strands[:, :, 0] += envelope[:, :, 0] * (spread[:, None]*22. + wave[:, :, 0]*5.5)
    strands[:, :, 1] += envelope[:, :, 0] * (wave[:, :, 0]*3.2 + spread[:, None]*4.)
    strands[:, :, 2] += envelope[:, :, 0] * (wave[:, :, 0]*2.4 + side[:, None]*1.2)
    strands[:, :, 2] = np.minimum(strands[:, :, 2], 69.)
    strands[:, 0] = root
    strands[:, -1] = guides[:, -1]

    result = {key: np.array(value, copy=True) for key, value in hair.items()}
    result['points'] = np.concatenate((points.copy(), strands.astype(points.dtype)))
    result['scalp_ids'] = np.concatenate((scalp_ids.copy(), rear_ids[per_root]))
    result['orange'] = np.concatenate((orange.copy(), np.zeros(count, dtype=bool)))
    result['shade'] = np.concatenate((shade.copy(), rng.lognormal(-.08, .24, count).astype(shade.dtype)))
    return result
