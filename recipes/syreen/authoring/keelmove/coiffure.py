"""Fit the registered groom to the scalp envelope while retaining rooted flow."""

import numpy as np


def _ease(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


def shape(hair):
    """Return a copy whose outer silhouette follows the registered head surface."""
    if not isinstance(hair, dict) or not {'points', 'orange', 'scalp_ids'} <= hair.keys():
        raise ValueError("hair must contain points, orange, and scalp_ids")
    source = np.asarray(hair['points'])
    orange = np.asarray(hair['orange'], dtype=bool)
    scalp_ids = np.asarray(hair['scalp_ids'])
    if source.ndim != 3 or source.shape[1:] != (86, 3):
        raise ValueError("hair points must have shape (fibers, 86, 3)")
    if orange.shape != (len(source),) or scalp_ids.shape != (len(source),):
        raise ValueError("orange and scalp_ids must contain one entry per fiber")
    if not np.isfinite(source).all():
        raise ValueError("hair points must be finite")

    result = dict(hair)
    points = source.copy()
    result['points'] = points
    roots = source[:, 0].astype(np.float64)
    u = np.linspace(0., 1., source.shape[1], dtype=np.float64)[None, :]
    # Start the silhouette fit beyond the registered contact samples so the
    # first visible movement remains a small, continuous step from each root.
    rooted = _ease((u - .035) / .16)

    # Use the registered scalp-root envelope as the local fit, centered on the
    # groom's symmetry axis. Compress only excursions beyond that envelope.
    center_x = float(np.median(roots[:, 0]))
    dark = ~orange
    crown = dark & (roots[:, 1] > 320.) & (roots[:, 2] > 115.)
    ids = np.flatnonzero(crown)
    if ids.size:
        r = roots[ids]
        side = np.sign(r[:, 0] - center_x)
        side[side == 0.] = 1.
        # A slightly fuller rear crown and narrower temple edge follow the
        # measured vertical distribution of scalp roots rather than a global scale.
        limit = 67. + 7. * _ease((r[:, 1] - 320.) / 48.)
        x = source[ids, :, 0].astype(np.float64)
        radius = np.maximum((x - center_x) * side[:, None], 0.)
        excess = np.maximum(radius - limit[:, None], 0.)
        fitted = radius - excess * .56
        blend = rooted * (1. - .10 * _ease((u - .72) / .28))
        points[ids, :, 0] = (center_x + side[:, None] *
                             (radius * (1. - blend) + fitted * blend)).astype(points.dtype)

        # Round the top from the scalp outward. This cap only acts on height
        # above the fitted skull envelope and eases in over the strand length.
        top = 374. + 4. * _ease((r[:, 1] - 325.) / 45.)
        y = source[ids, :, 1].astype(np.float64)
        upper_excess = np.maximum(y - top[:, None], 0.)
        softened = y - upper_excess * .42
        points[ids, :, 1] = (y * (1. - rooted) + softened * rooted).astype(points.dtype)
        # Small, low-frequency variation avoids a planar crown edge.
        phase = (r[:, 0] * .071 + r[:, 2] * .053)[:, None]
        roll = np.sin(phase + 2. * np.pi * u) * 1.7 * rooted
        points[ids, :, 1] += roll.astype(points.dtype)

    # Let the existing temple paths continue their direction into a long,
    # softly varied shoulder drape. No sampled segment is replaced: the
    # displacement has a zero first derivative at its start and a tapered tip.
    temple = (dark & (roots[:, 1] > 280.) & (roots[:, 2] > 70.) &
              (roots[:, 2] < 180.))
    ids = np.flatnonzero(temple)
    if ids.size:
        original_tip_y = source[ids, -1, 1].astype(np.float64)
        # Lower the shorter existing ends most, preserving the high outer
        # layer so the terminal silhouette remains staggered and shoulder-wide.
        amount = 30. + 36. * (1. - _ease((original_tip_y - 28.) / 24.))
        amount = np.clip(amount, 30., 66.)
        tail = _ease((u - .52) / .48)
        arc = tail * (amount[:, None] + 3.5 * np.sin(2. * np.pi * u +
                                                   (ids * .61803398875)[:, None]))
        points[ids, :, 1] -= arc.astype(points.dtype)
        phase = (ids * .61803398875)[:, None]
        wave = np.sin(2. * np.pi * u + phase)
        width = _ease((u - .46) / .54)
        side = np.sign(roots[ids, 0] - center_x)
        side[side == 0.] = 1.
        points[ids, :, 0] += (side[:, None] *
                              (4.0 * wave + 3.0 * np.sin(np.pi * u + phase)) * width).astype(points.dtype)
        points[ids, :, 2] -= (8. * width + 2.0 * np.sin(phase + u * 5.) * width).astype(points.dtype)

    # Keep a single copper identity: fit its actual centerline and retain 35%
    # of each strand's residual. The six-sample phase-in protects the scalp
    # contact before the narrow lock emerges from beneath the dark bundle.
    if orange.any():
        copper = source[orange].astype(np.float64)
        centerline = copper.mean(axis=0)
        residual = copper - centerline[None, :, :]
        phase_in = _ease(np.arange(source.shape[1], dtype=np.float64) / 6.)
        blend = phase_in[None, :, None]
        fitted = centerline[None, :, :] + .35 * residual
        fitted[:, :, 2] -= (4.0 * np.sin(np.pi * phase_in))[None, :]
        points[orange] = (copper * (1. - blend) + fitted * blend).astype(points.dtype)

    points[:, 0] = source[:, 0]
    return result
