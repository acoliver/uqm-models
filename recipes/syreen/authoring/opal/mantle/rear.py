"""Add a scalp-rooted rear cap and long back fan to an existing groom."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from opal import recovery as r


def _nearest(tree: cKDTree, points: np.ndarray) -> np.ndarray:
    return tree.data[tree.query(points)[1]]


def extend(hair: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return a copied groom with dense rear-scalp fibers flowing into the nape."""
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
    scalp = body[head_ids]
    # The frontal hairline sits at the large-y edge; keep the new roots behind it.
    rear_ids = head_ids[(scalp[:, 1] < 210.) & (scalp[:, 2] > 135.)]
    rear = body[rear_ids]
    if len(rear) < 100:
        raise ValueError('fitted head has too few rear-scalp vertices')

    rng = np.random.default_rng(76412)
    count = 6200
    samples = points.shape[1]
    roots = rear[rng.integers(0, len(rear), count)]
    # Sweep a tapered, distinctly wavy cap from each real scalp vertex down
    # across the posterior head and into a broad fan that rests on the body.
    u = np.linspace(0., 1., samples)[None, :, None]
    phase = rng.uniform(0., 2*np.pi, (count, 1, 1))
    wave_count = rng.uniform(1.35, 2.8, (count, 1, 1))
    width = rng.uniform(3.0, 9.5, (count, 1, 1))
    side = rng.choice((-1., 1.), (count, 1, 1))
    root_x = roots[:, 0:1]
    root_y = roots[:, 1:2]
    root_z = roots[:, 2:3]

    # During the first part, fibers follow the scalp's actual posterior contour.
    cap_t = np.clip(u[0, :, 0] / .48, 0., 1.)
    cap_target = np.empty((count, samples, 3), dtype=np.float64)
    cap_target[:, :, 0] = roots[:, 0, None] + side[:, 0, 0, None] * (9. + 26. * cap_t)
    cap_target[:, :, 1] = roots[:, 1, None] - 58. * cap_t
    cap_target[:, :, 2] = roots[:, 2, None] - 39. * cap_t
    scalp_path = _nearest(cKDTree(scalp), cap_target.reshape(-1, 3)).reshape(count, samples, 3)
    # Raise fibers just off the scalp without allowing a detached cap.
    cap_normal = scalp_path - np.array([487.7, 242.9, 140.4])
    cap_normal /= np.maximum(np.linalg.norm(cap_normal, axis=2, keepdims=True), 1e-8)
    cap_path = scalp_path + cap_normal * (2.0 + 2.0*np.sin(np.pi*u))
    cap_path[:, 0] = roots

    t = np.clip((u - .38) / .62, 0., 1.)
    # A loose fan follows the shoulder/back direction and ends on fitted body.
    end_x = roots[:, 0] + side[:, 0, 0] * rng.uniform(28., 92., count)
    end_y = rng.uniform(103., 145., count)
    end_z = roots[:, 2] - rng.uniform(92., 142., count)
    target = np.column_stack((end_x, end_y, end_z))
    tips = _nearest(cKDTree(body), target)
    eased = t*t*(3.-2.*t)
    fan = cap_path[:, -1:, :] + eased * (tips[:, None, :] - cap_path[:, -1:, :])
    fan += np.sin(np.pi*t) * np.stack((
        side[:, :, 0] * width[:, :, 0] * np.sin(2*np.pi*wave_count[:, :, 0]*t[:, :, 0]+phase[:, :, 0]),
        4.5*np.sin(2*np.pi*wave_count[:, :, 0]*t[:, :, 0]+phase[:, :, 0]*.7),
        7.0*np.sin(2*np.pi*wave_count[:, :, 0]*t[:, :, 0]+phase[:, :, 0]*.55)), axis=-1)
    strands = np.where(u < .48, cap_path, fan)
    blend = np.clip((u - .42) / .12, 0., 1.)
    strands = cap_path*(1.-blend) + fan*blend
    # Recess the posterior fibers behind the face in the portrait camera while
    # retaining their exact scalp attachment and following the back silhouette.
    recess = np.sin(np.pi * u[0, :, 0])
    strands[:, :, 1] -= 16. * recess[None, :]
    strands[:, :, 2] -= 92. * recess[None, :]
    strands[:, 0] = roots
    strands[:, -1] = tips

    added_ids = np.array([head_ids[np.argmin(np.sum((body[head_ids]-root)**2, axis=1))]
                          for root in roots], dtype=scalp_ids.dtype)
    result = {key: np.array(value, copy=True) for key, value in hair.items()}
    result['points'] = np.concatenate((points.copy(), strands.astype(points.dtype)))
    result['scalp_ids'] = np.concatenate((scalp_ids.copy(), added_ids))
    result['orange'] = np.concatenate((orange.copy(), np.zeros(count, dtype=bool)))
    result['shade'] = np.concatenate((shade.copy(), rng.lognormal(-.08, .24, count).astype(shade.dtype)))
    return result
