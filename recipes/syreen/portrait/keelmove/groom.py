"""Non-destructive, head-space shaping for the registered rooted groom."""

import numpy as np
from scipy.interpolate import CubicSpline


def refine(hair):
    """Route visible shoulder locks forward and blend dark fibers around the streak."""
    if "points" not in hair or "orange" not in hair:
        raise ValueError("hair must contain 'points' and 'orange'")
    source = np.asarray(hair["points"])
    orange = np.asarray(hair["orange"], dtype=bool)
    if source.ndim != 3 or source.shape[1] != 86 or source.shape[2] != 3:
        raise ValueError("hair points must have shape (fibers, 86, 3)")
    if orange.shape != (len(source),):
        raise ValueError("orange must contain one flag per fiber")

    result = dict(hair)
    points = source.copy()
    result["points"] = points
    u = np.linspace(0., 1., source.shape[1], dtype=np.float32)

    middle = source[:, 55:66]
    anterior = ((np.max(middle[:, :, 0], axis=1) > 530.) &
                (np.max(middle[:, :, 2], axis=1) > 60.))
    shoulder = (anterior | (source[:, -1, 0] > 500.)) & ~orange
    shoulder[-12000:] = False  # Cape posterior fan
    indices = np.flatnonzero(shoulder)
    if indices.size:
        curves = source[shoulder]
        anchors = curves[:, 60, (0, 2)]
        bins = np.floor(anchors / 18.).astype(np.int32)
        _, cluster = np.unique(bins, axis=0, return_inverse=True)
        centers = np.zeros((cluster.max() + 1, 2), dtype=np.float32)
        counts = np.bincount(cluster)
        np.add.at(centers, cluster, anchors)
        centers /= counts[:, None]
        offset = anchors - centers[cluster]
        group_center = centers[cluster]
        lift = 26. + 12. * np.sin(group_center[:, 0] * .035) + 8. * np.cos(
            group_center[:, 1] * .045)
        lift += np.clip(offset[:, 0] * .24, -5., 5.)
        phase = np.arctan2(offset[:, 1], offset[:, 0] + 1e-4)
        ramp = np.clip((u - .38) / .62, 0., 1.)
        ramp = ramp * ramp * (3. - 2. * ramp)
        curve = np.sin(np.pi * np.clip((u - .38) / .62, 0., 1.))
        points[shoulder, :, 1] += ramp[None, :] * lift[:, None]
        points[shoulder, :, 0] += ramp[None, :] * (offset[:, 0, None] * .12 +
                                                     3. * np.sin(phase[:, None]) * curve)
        points[shoulder, :, 2] += ramp[None, :] * (offset[:, 1, None] * .10 +
                                                     2.5 * np.cos(phase[:, None]) * curve)

        tail_start = .72
        remap = np.broadcast_to(u, (len(indices), len(u))).copy()
        tail = u >= tail_start
        local = (u[tail] - tail_start) / (1. - tail_start)
        taper_power = 1.32 + .16 * np.clip((lift - lift.mean()) / 10., -1., 1.)
        remap[:, tail] = tail_start + (1. - tail_start) * (
            1. - (1. - local[None, :]) ** taper_power[:, None])
        original = points[shoulder].copy()
        sample = remap * (source.shape[1] - 1)
        lower = np.floor(sample).astype(np.int32)
        upper = np.minimum(lower + 1, source.shape[1] - 1)
        fraction = (sample - lower).astype(np.float32)
        row = np.arange(len(indices))[:, None]
        points[shoulder] = (original[row, lower, :] * (1. - fraction[:, :, None]) +
                            original[row, upper, :] * fraction[:, :, None])
        points[shoulder, :32] = source[shoulder, :32]

    candidates = np.flatnonzero(shoulder & (source[:, 60, 0] > 535.) &
                                 (source[:, -1, 0] > 500.))
    front = candidates[np.argsort(source[candidates, 60, 2], kind='stable')[-2000:]]
    front = front[np.argsort(source[front, 60, 0], kind='stable')]
    _shape_scalp_flow(points, source, orange, shoulder)
    _drape(points, front)
    if orange.any():
        shared = np.isin(hair['scalp_ids'], hair['scalp_ids'][orange]) & ~orange
        shared[-12000:] = False
        # Only guide temple siblings. A shared root can also lead into the train.
        nearby = shared & (source[:, 40, 0] < 414) & (source[:, 60, 0] > 350)
        _nest(points, np.flatnonzero(nearby), source[orange])
    _route_temple_curls(points, source, orange, hair["scalp_ids"])
    return result


def _route_temple_curls(points, source, orange, scalp_ids):
    """Replace the shared portrait's short temple extension with shoulder curls."""
    from opal.fall import drape

    native = drape.waves()
    count = len(native["points"])
    if (count > len(source) or
            not np.array_equal(native["scalp_ids"], scalp_ids[:count])):
        raise ValueError("native temple guides must match the groom's native strand prefix")
    original = native["points"]
    temple = ((original[:, -1, 0] > 315.) & (original[:, -1, 0] < 425.) &
              ~native["orange"])
    ids = np.flatnonzero(temple)
    if not ids.size:
        return

    start = points[ids, 45].copy()
    incoming = points[ids, 45] - points[ids, 44]
    incoming /= np.maximum(np.linalg.norm(incoming, axis=1, keepdims=True), 1e-6)
    phase = (ids * .61803398875) % (2. * np.pi)
    side = np.where(np.sin(phase) < 0., -1., 1.)
    spread = 7. + 15. * (.5 + .5 * np.sin(phase * 1.7))
    p0 = start
    p1 = start + incoming * 16.
    p2 = start + np.column_stack((side * (18. + spread * .65),
                                  -126. - 10. * np.cos(phase),
                                  -55. + 8. * np.sin(phase * 1.3)))
    terminal = 40. + 34. * np.sin(phase * 1.23) + 12. * np.cos(phase * .71)
    p3 = np.column_stack((start[:, 0] + side * (8. + spread * .45),
                          terminal, -78. + 18. * np.cos(phase * .8)))
    t = np.linspace(0., 1., source.shape[1] - 45, dtype=np.float32)[None, :, None]
    one = 1. - t
    curve = (one**3 * p0[:, None] + 3. * one**2 * t * p1[:, None] +
             3. * one * t**2 * p2[:, None] + t**3 * p3[:, None])
    wave = np.sin(t * (2.2 * np.pi + (phase % 1.)[:, None, None] * .7) +
                  phase[:, None, None])
    envelope = np.maximum(np.sin(np.pi * t), 0.) ** .8
    curve[:, :, 0] += side[:, None] * wave[:, :, 0] * (5. + spread[:, None] * .22) * envelope[:, :, 0]
    curve[:, :, 1] += np.cos(t[:, :, 0] * 2.1 * np.pi + phase[:, None]) * 4.5 * envelope[:, :, 0]
    curve[:, :, 2] += wave[:, :, 0] * 5. * envelope[:, :, 0]
    lower = _ease(t[:, :, 0] / .22)
    rearward = (_ease((t[:, :, 0] - .025) / (.26 - .025)) *
                (1. - _ease((t[:, :, 0] - .62) / (.98 - .62))))
    curve[:, :, 1] -= 55. * lower
    curve[:, :, 2] -= 85. * rearward
    points[ids, 45:] = curve


def _ease(t):
    t = np.clip(t, 0., 1.)
    return t * t * (3. - 2. * t)


def _shape_scalp_flow(points, source, orange, shoulder):
    """Shape the crown, hairline, and rear sheet without loosening their roots."""
    roots = source[:, 0]
    u = np.linspace(0., 1., source.shape[1], dtype=np.float32)[None, :]
    dark = ~orange

    crown = dark & (roots[:, 1] > 320.) & (roots[:, 2] > 115.)
    ids = np.flatnonzero(crown)
    if ids.size:
        r = roots[ids]
        side = np.tanh((r[:, 0] - 478.) / 24.)[:, None]
        phase = ((r[:, 0] * .173 + r[:, 1] * .097 + r[:, 2] * .131) %
                 (2. * np.pi))[:, None]
        envelope = _ease(u / .18) * (1. - _ease((u - .82) / .18))
        wave = np.sin(2. * np.pi * u + phase)
        # Keep the part's flow subtle at the temples instead of fanning roots out.
        temple = np.clip((np.abs(r[:, 0] - 478.) - 8.) / 35., 0., 1.)[:, None]
        dx = (side * (5. + 2. * np.cos(phase)) + 2.2 * wave) * envelope * temple
        dy = (side * 2.5 + 2.8 * np.sin(phase * 1.7 + 2. * np.pi * u)) * envelope
        outer = np.clip((np.abs(r[:, 0] - 478.) - 3.) / 24., 0., 1.)[:, None]
        lower = 12. + (14. + 3. * np.sin(phase)) * outer
        dy -= lower * envelope
        dz = (-7.0 + 4.0 * np.cos(2. * np.pi * u + phase * .8)) * envelope
        points[ids] += np.stack(np.broadcast_arrays(dx, dy, dz), axis=2)

    hairline = dark & (roots[:, 1] > 348.) & (roots[:, 2] > 70.) & (roots[:, 2] < 155.)
    ids = np.flatnonzero(hairline)
    if ids.size:
        r = roots[ids]
        side = np.tanh((r[:, 0] - 478.) / 24.)[:, None]
        phase = ((r[:, 0] * .29 + r[:, 2] * .41) % (2. * np.pi))[:, None]
        envelope = np.exp(-np.square((u - .28) / .20)) * _ease(u / .12)
        amplitude = 2.0 + 3.0 * (.5 + .5 * np.sin(phase))
        dx = side * 2.0 * envelope + amplitude * np.sin(phase + u * 8.) * envelope
        dy = (1.5 + 1.8 * np.cos(phase)) * envelope
        dz = side * 1.5 * envelope + 1.8 * np.cos(phase + u * 7.) * envelope
        points[ids] += np.stack(np.broadcast_arrays(dx, dy, dz), axis=2)

    # Select the visible rear sheet by its physical position, not root label:
    # its strands cross the X 280-405, Y>170, low-Z band on the way back.
    band = ((source[:, 42:80, 0] > 280.) & (source[:, 42:80, 0] < 405.) &
            (source[:, 42:80, 1] > 170.) & (source[:, 42:80, 2] < 105.)).any(axis=1)
    rear = dark & band & (roots[:, 1] > 170.)
    ids = np.flatnonzero(rear)
    if ids.size:
        r = roots[ids]
        phase = (r[:, 0] * .11 + r[:, 1] * .07 + r[:, 2] * .19)[:, None]
        bend = _ease((u - .30) / .34) * (1. - _ease((u - .88) / .12))
        amplitude = 17. + 7. * (.5 + .5 * np.sin(phase))
        points[ids, :, 1] -= amplitude * bend
        points[ids, :, 1] += (2.8 + 1.5 * np.sin(phase)) * np.sin(phase + u * 9.) * bend
        points[ids, :, 2] -= (24. + 8. * (.5 + .5 * np.cos(phase))) * bend
        points[ids, :, 2] += 4.5 * np.sin(phase * .7 + u * 5.) * bend

    # The long rear locks cross the silhouette from behind the ear before
    # settling on the back. Drop only that measured flow below the shoulder.
    tail = (dark & (roots[:, 0] > 400.) & (roots[:, 0] < 500.) &
            (roots[:, 1] > 300.) & (source[:, 70, 0] < 180.) &
            (source[:, 70, 1] > 90.))
    ids = np.flatnonzero(tail)
    if ids.size:
        drop = _ease((u - .22) / .48) * (1. - _ease((u - .90) / .10))
        points[ids, :, 1] -= 128. * drop
        points[ids, :, 2] -= 36. * drop


def _drape(points, front):
    # X/Y guides in the dressed model's mm frame. Layer the ends diagonally
    # across the shoulder. Its forward Z rises from 60 to 85 toward the strap.
    rng = np.random.default_rng(318)
    guides = [
        [(552,157),(545,116),(557,85),(558,72),(546,55)],
        [(557,158),(548,117),(565,78),(557,54),(543,36)],
        [(566,154),(554,116),(572,74),(568,49),(546,19)],
        [(570,158),(562,122),(578,83),(581,64),(568,43)],
        [(581,164),(569,124),(586,88),(580,65),(565,32)],
        [(585,161),(578,119),(591,94),(593,81),(582,60)],
    ]
    for k, ids in enumerate(np.array_split(front, len(guides))):
        n = len(ids)
        if not n:
            continue
        u = np.linspace(0, 1, 32)[None, :]
        # Vary length *along* the common path. Gathering all tips at a single
        # Y or independently jittering their X destroys the curl's tangent.
        length = rng.normal(.952,.061,(n,1)).clip(.77,1.06)
        t = u + (length - 1.) * u**2
        path = CubicSpline([.32,.5,.72,.85,1.], guides[k],bc_type='natural')(t)
        width = 1. - .74 * _ease((u-.68)/.32)
        lateral = rng.normal(0,3.8,(n,1)) * width
        phase = rng.uniform(0,2*np.pi,(n,1))
        path[:,:,0] += lateral + 1.4 * np.sin(phase+t*14) * width
        path[:,:,1] += .33 * lateral
        z = 92 + 5*np.cos(k*2.6) + 15*(1.-u) + rng.normal(0,2.2,(n,1))*width
        target = np.dstack((path,z))
        original = points[ids,54:]
        points[ids,54:] = original + _ease(u/.43)[...,None]*(target-original)


def _nest(points, ids, lock):
    rng = np.random.default_rng(886)
    u = np.linspace(0, 1, 86)[None, 32:]
    center = CubicSpline(np.linspace(0, 1, 86), lock.mean(axis=0))
    # The darker strands end at different stations of the same wave. Keep
    # several interleaved strands at the surface, with most under the copper.
    # Match the original lock's tip distribution along its terminal tangent.
    # Using only its average spline makes all the dark fibers stop together.
    t = u - _ease((u-.60)/.4)*rng.uniform(0.,.105,(len(ids),1))
    target = center(t)
    ends = lock[rng.integers(len(lock),size=len(ids)), -1]
    tangent = np.array([.81,.58,.09])
    length = ((ends - lock[:,-1].mean(axis=0)) @ tangent).clip(-16.,16.)
    target += _ease((u-.72)/.28)[...,None] * length[:,None,None] * tangent
    width = 1. - .87 * _ease((u-.80)/.2)
    phase = rng.uniform(0,2*np.pi,(len(ids),1))
    cross = (rng.normal(-2.,7.2,(len(ids),1)).clip(-17,11) + 2.2*np.sin(13*t+phase))*width
    target[:,:,0] += cross
    target[:,:,1] -= .44*cross
    target[:,:,2] += rng.normal(-4.,4.4,(len(ids),1)).clip(-11,6)*width + 1.6*np.sin(t*13+phase)
    target[:,:,2] = np.maximum(125., target[:,:,2])
    original = points[ids,32:]
    points[ids,32:] = original + _ease((u-.38)/.24)[...,None]*(target-original)
