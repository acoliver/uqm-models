"""Deterministic, scalp-following streamline grooms for portrait meshes.

The groom is integrated through a regional tangent field on the stereographic
scalp chart. Character-specific controls live in ``PRESETS``; field sampling,
streamline integration, and strand construction are reusable.
"""

from pathlib import Path

import numpy as np

from human_face import scalp

ORIGIN = scalp.ORIGIN.copy()
COMMANDER = "commander"

# Controls are chart-space millimetres / degrees, independent of mesh vertices.
PRESETS = {
    COMMANDER: {
        "part_x": 28.0,
        "front_sweep": -1.55,
        "backward": -0.91,
        "side_flow": 0.42,
        "front_start": 49.0,
        "length_front": 66.0,
        "length_side": 58.0,
        "length_crown": 49.0,
        "length_nape": 34.0,
        "wave_front": 4.0,
        "wave_side": 2.8,
        "wave_crown": 2.6,
        "lift_front": 12.5,
        "lift_crown": 13.2,
        "lift_side": 4.5,
        "lift_nape": 2.3,
        # Chart station, span, descent, tip turn. The three crests overlap
        # along the part and separate as they fall across the temple.
        "forelock": ((-17., 45., 11., 5.), (-9., 53., 29., 8.), (-1., 42., 7., 4.)),
        "wave_centers": (-48.0, -36.0, -24.0, -14.0),
        "wave_spans": (7.0, 8.0, 8.0, 7.0),
        "wave_lifts": (11.0, 9.0, 7.0, 5.0),
        "wave_drops": (0.0, 2.5, 6.0, 9.0),
        "wave_returns": (4.0, 3.0, 2.0, 1.0),
        "center_crest_x": (-6.0, 9.0, 32.0),
        "center_crest_back": (65.0, 83.0, 102.0),
        "center_crest_up": 17.0,
        "center_crest_z": -16.0,
        "center_crest_wave": 2.4,
        "center_crest_limit": 32.0,
    },
}

smooth = scalp.smooth


def _divided_sweep(paths, x, back, t, controls=None):
    """Shape the forelock as lifted, nested wave families with open returns."""
    if controls is None:
        controls = PRESETS[COMMANDER]
    centers, spans, lift_amounts, drop_amounts, return_amounts = (
        np.asarray(controls['wave_' + name], dtype=float)
        for name in ('centers', 'spans', 'lifts', 'drops', 'returns')
    )
    family = np.exp(-0.5 * ((x[:, None] - centers[None, :]) / spans[None, :]) ** 2)
    family /= np.maximum(family.sum(axis=1, keepdims=True), 1e-12)
    front_gate = smooth((back - 63.0) / 13.0) * smooth((104.0 - back) / 15.0)
    # The middle forehead is intentionally left open; bands end before the
    # central crest rather than filling the hairline with a continuous cap.
    aperture = 1.0 - 0.98 * np.exp(-0.5 * ((x + 7.0) / 6.5) ** 2)
    left_wave_gate = smooth((-x - 8.0) / 5.0)
    family *= front_gate[:, None] * aperture[:, None] * left_wave_gate[:, None]
    phase = 0.22 * x + 0.16 * back
    v = t.reshape(1, -1)
    rise = np.sin(np.pi * np.clip(v, 0.0, 1.0))
    wave_phase = phase[:, None] + np.linspace(0., 2.8, len(centers))[None, :]
    lateral = np.sum(family[:, None, :] * (
        7.0 * np.sin(2.0 * np.pi * v[:, :, None] + wave_phase[:, None, :])
        * rise[:, :, None]
        + return_amounts[None, None, :] * smooth((v[:, :, None] - 0.72) / 0.28)
    ), axis=2)
    lift = np.sum(family * lift_amounts[None, :], axis=1)
    drop = np.sum(family * drop_amounts[None, :], axis=1)
    paths[:, :, 0] += lateral
    paths[:, :, 1] += lift[:, None] * rise - drop[:, None] * smooth((v - 0.55) / 0.45)


def _unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=1, keepdims=True), 1e-9)


def _field(uv, controls):
    """Return a smooth, normalized regional comb direction in chart space."""
    x, back = uv.T
    part_delta = x - controls["part_x"]
    front = scalp.smooth((back - controls["front_start"]) / 40.0)
    crown = scalp.smooth((back + 8.0) / 37.0) * scalp.smooth((112.0 - back) / 28.0)
    side = scalp.smooth((np.abs(x) - 30.0) / 45.0)
    across = np.tanh(part_delta / 21.0)
    # A low-amplitude spatial modulation creates broad, non-periodic S turns.
    modulation = (0.12 * np.sin(back * 0.043 + x * 0.019)
                  + 0.07 * np.sin(x * 0.061 - back * 0.027))
    dx = controls["front_sweep"] * front + controls["side_flow"] * across * side
    dx += modulation * (0.36 + 0.64 * crown)
    dy = controls["backward"] * (0.47 + 0.53 * front)
    dy += 0.15 * np.sin(x * 0.038 + back * 0.029) * crown
    dy += 0.12 * scalp.smooth((-back - 20.0) / 35.0)
    # On a polar chart a constant X drift slopes down over the ear. Blend
    # toward a path of constant latitude, then spiral toward the nape.
    radius=np.hypot(x,back)+1e-6
    temple=smooth((abs(x)-39)/54)*smooth((back+129)/85)
    slope=.47*np.sin(.066*radius+.069*back)+.13-.54*smooth((-back-5)/63)-.94*smooth((radius-131)/50)
    dx=dx*(1-temple)+temple*np.sign(x)*(back-slope*abs(x))/radius
    dy=dy*(1-temple)-temple*(abs(x)+slope*back)/radius
    crown_turn=smooth((-back-22)/73)
    dx+=crown_turn*(-.31+.48*np.sin(.053*back+.019*x))
    return _unit(np.column_stack((dx, dy)))


def _wave_amplitude(uv, controls):
    """Blend broad wave amplitude across the forelock, sides, and crown."""
    x, back = uv.T
    front = smooth((back - 35.0) / 38.0) * smooth((100.0 - np.abs(x)) / 50.0)
    side = smooth((np.abs(x) - 37.0) / 56.0)
    crown = np.maximum(0.0, 1.0 - np.maximum(front, side))
    weights = np.column_stack((front, side, crown))
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)
    amplitudes = np.array([controls["wave_front"], controls["wave_side"], controls["wave_crown"]])
    return weights @ amplitudes


def _integrate(roots_uv, length, phase, controls):
    """Integrate streamlines with midpoint steps and correlated broad waves."""
    count = len(roots_uv)
    t = np.linspace(0.0, 1.0, 30, dtype=np.float64)[None, :]
    pos = np.empty((count, 30, 2), dtype=np.float64)
    pos[:, 0] = roots_uv
    # Length is a path distance. Midpoint integration keeps direction changes
    # coherent while the displacement remains small relative to the scalp chart.
    step = length / 29.0
    for index in range(1, 30):
        current = pos[:, index - 1]
        direction = _field(current, controls)
        midpoint = current + direction * (step * 0.5)[:, None]
        direction = _field(midpoint, controls)
        pos[:, index] = current + direction * step[:, None]
    # Drive the swept wave by distance along each integrated path, so bends
    # retain their spacing when the tangent field changes around the temple.
    arc = np.concatenate((
        np.zeros((count, 1), dtype=np.float64),
        np.cumsum(np.linalg.norm(np.diff(pos, axis=1), axis=2), axis=1),
    ), axis=1)
    arc /= np.maximum(arc[:, -1:], 1e-9)
    frequency = (2.0 * np.pi * (1.05 + .22 * np.sin(phase)))[:, None]
    amplitude = _wave_amplitude(roots_uv, controls)
    tangent_phase = phase + .48 * np.sin(phase * .37 + roots_uv[:, 1] * .018)
    wave = np.sin(tangent_phase[:, None] + arc * frequency * .72)
    wave += .20 * np.sin(tangent_phase[:, None] * .61 - arc * 1.55)
    wave *= amplitude[:, None] * (.78 + .16 * np.sin(phase))[:, None]
    # Offset follows the local normal and fades at both ends, with an extra
    # broad bend through the forelock rise and the temple curl.
    for index in range(30):
        tangent = _field(pos[:, index], controls)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        front = smooth((roots_uv[:, 1] - 39.0) / 25.0)
        rise = np.sin(np.pi * np.clip(arc[:, index], 0.0, 1.0))
        curl = front * np.sin(2.0 * np.pi * arc[:, index] + tangent_phase)
        offset = wave[:, index] * rise + .42 * curl * rise
        pos[:, index] += normal * offset[:, None]
    return pos


def _build_layer(roots, root_uv, field, controls, rng, layer):
    count = len(roots["p"])
    x, back = root_uv.T
    radius=np.hypot(x,back)
    top=smooth((roots['p'][:,1]-1624)/60)
    edge=smooth((roots['margin']+4)/22)
    front_zone=smooth((back-28)/48)*smooth((98-abs(x))/50)
    side=smooth((abs(x)-37)/56)
    length=controls['length_crown']+side*(controls['length_side']-controls['length_crown'])
    length+=front_zone*(controls['length_front']-length)
    bend=.12*x+.18*back+.95*np.sin(.087*x-.06*back)
    route_length=(controls['length_nape']*(1-top)+top*length)*(.86+.13*np.sin(.14*x+.28*back)+rng.normal(0,.044,count))*(.6+.4*edge)
    route_length*=1-.55*smooth((-back-93)/116)
    phase=.17*radius+.085*x+1.8*np.sin(.08*x+.097*back)+.9*np.sin(bend)+rng.normal(0,.15,count)
    paths_uv = _integrate(root_uv, route_length, phase, controls)
    # Below the ear, transition from swept sides to a natural short fall.
    low=smooth((1637-roots['p'][:,1])/46)
    tail=root_uv/np.maximum(1.,radius[:,None])
    target=root_uv[:,None,:]+tail[:,None,:]*np.linspace(0,40,30)[None,:,None]
    paths_uv+=low[:,None,None]*(target-paths_uv)
    t=np.linspace(0,1,30)[None,:]
    # A broad forward roll leaves the part before folding over the hairline.
    fore=front_zone*smooth((back-39)/27)*smooth((controls['part_x']+12-x)/23)
    roll=np.sin(np.pi*t**.82)*(.8+.2*np.cos(phase[:,None]+3*t))
    paths_uv[:,:,1]+=fore[:,None]*roll*(16+18*layer)
    paths_uv[:,:,0]-=fore[:,None]*roll*(18+5*layer)
    flattened = paths_uv.reshape(-1, 2)
    scalp_points, normal = scalp.unchart(flattened, field)
    scalp_points = scalp_points.reshape(count, 30, 3)
    normal = normal.reshape(count, 30, 3)
    root_position = roots["p"]
    # Attach exactly to mesh barycentrics, then blend onto the interpolated
    # scalp envelope over the first two samples to avoid seams at the roots.
    delta = root_position - scalp_points[:, 0]
    blend = np.array([1.0, .42, .12] + [0.0] * 27)[None, :, None]
    region=(1-side)*controls['lift_crown']+side*controls['lift_side']
    region=region*(1-front_zone)+controls['lift_front']*front_zone
    peak=((1-top)*controls['lift_nape']+top*region)*(.63+.37*edge)*(1+.23*np.cos(phase)+.14*np.sin(bend)+rng.normal(0,.032,count))
    peak*= [.54,1.05,1.12][layer]
    ridge=np.sin(phase[:,None]+t*3.8)+.18*np.sin(2*phase[:,None]-t*5.0)
    lift=peak[:,None]*(np.sin(np.pi*t**.78)*.90+.18*t)+_wave_amplitude(root_uv, controls)[:,None]*ridge*np.sin(np.pi*t)*.42
    lift+=fore[:,None]*roll*(3+4*layer)
    forelock_zone = (smooth((back - 60.0) / 14.0)
                     * smooth((x + 58.0) / 12.0)
                     * smooth((12.0 - x) / 12.0))
    lift += 1.4 * forelock_zone[:, None] * np.sin(np.pi * t)
    # Continuous saturation in the radial direction leaves a rounded arc.
    room=np.minimum((1750.8-scalp_points[:,:,1])/np.maximum(.01,normal[:,:,1]),(84.3-abs(scalp_points[:,:,0]))/np.maximum(.01,abs(normal[:,:,0])))
    room=np.minimum(room,(79.6+scalp_points[:,:,2])/np.maximum(.01,-normal[:,:,2]))
    room=np.minimum(room,(143.8-scalp_points[:,:,2])/np.maximum(.01,normal[:,:,2]))
    room=np.maximum(.1,room);lift=np.maximum(0,lift);lift=np.minimum(lift,room*.63)+room*.37*np.tanh(np.maximum(0,lift-.63*room)/(.37*room))
    points=scalp_points+normal*lift[:,:,None]+delta[:,None,:]*blend
    points[:, :, 2] += .55 * forelock_zone[:, None] * np.sin(np.pi * t)
    points[:,0]=root_position
    width=rng.uniform(.092,.158,count)*[1,.68,.28][layer]*(.32+.68*edge)*(.30+.70*smooth((root_position[:,1]-1590)/55))
    # Forelock leaders carry the visible mass; secondary layers remain tapered
    # filaments so the broader sweep does not become a blunt fringe.
    width *= 1.0 + front_zone * [1.35, .62, .18][layer]
    width *= 1.0 - .58 * smooth((-back - 55.0) / 22.0)
    shade=rng.uniform(.78,1.13,count)*(1+.14*np.sin(phase)+.1*np.cos(.09*x-.15*back))
    return {
        "points": points.astype(np.float32),
        "ids": roots["ids"].astype(np.int64),
        "bc": roots["bc"].astype(np.float64),
        "width": width.astype(np.float32),
        "layer": np.full(count, layer, dtype=np.int8),
        "lift": lift.astype(np.float32),
        "shade": shade.astype(np.float32),
        "silver": np.zeros(count, dtype=bool),
    }


def _keep_above_scalp(bundle, field):
    """Smoothly lift strand bodies that group cohesion moves below the scalp."""
    points = bundle["points"].astype(np.float64)
    for _ in range(4):
        uv = scalp.chart(points.reshape(-1, 3))[0]
        scalp_points, normal = scalp.unchart(uv, field)
        scalp_points = scalp_points.reshape(points.shape)
        normal = normal.reshape(points.shape)
        clearance = np.sum((points - scalp_points) * normal, axis=2)
        penetration = np.maximum(0.0, -clearance)
        correction = penetration + 0.25 * (
            np.logaddexp(0.0, -penetration / 0.25) - np.log(2.0)
        )
        points += normal * correction[:, :, None]
    points[:, 0] = bundle["points"][:, 0]
    bundle["points"] = points.astype(np.float32)



def _cohere_temple_tips(bundle, controls=None):
    """Blend a turning front wave into the integrated scalp flow."""
    points = bundle["points"]
    x, back = scalp.chart(points[:, 0])[0].T
    field = (smooth((back - 48.0) / 21.0)
             * smooth((x + 78.0) / 22.0)
             * smooth((42.0 - x) / 27.0))
    ids = np.flatnonzero(field > 0.0)
    x, back = x[ids], back[ids]
    roots = points[ids, 0].astype(np.float64)
    phase = .18 * x + .054 * back + .62 * np.sin(.093 * x - .14 * back)
    layer = bundle["layer"][ids].astype(np.float64)
    scatter = 2.0 * bundle["bc"][ids, 0] - .62

    if controls is None:
        controls = PRESETS[COMMANDER]
    left_lift = smooth((-x - 3.) / 32.)
    temple = smooth((9. - x) / 34.)
    station, span, drop, turn = np.asarray(controls['forelock'], dtype=float).T
    # Part-relative distance groups roots independently of triangle IDs.
    across = x + 2.4 * np.sin(.26 * back + .19 * x)
    weights = np.exp(-.5 * ((across[:, None] - station) / 3.2) ** 2)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.e-12)
    gate = smooth((back - 68.) / 15.) * smooth((103. - back) / 12.)
    gate *= smooth((x + 32.) / 14.) * smooth((13. - x) / 12.)
    leader = np.cos(.28 * x + .21 * back + .52 * np.sin(.26*x - .15*back))
    group = np.sin(.35 * x - .32 * back + .22 * phase)
    reach = (weights @ span + 3.2 * group + scatter) * gate
    descent = (weights @ drop + 3.8 * leader + scatter) * gate
    curl = weights @ turn * gate
    crest = 18. + 3. * left_lift + 1.2 * layer + 3. * leader
    end = roots + np.column_stack((
        -21. - 3.*left_lift + 2.*group - (reach - gate * 21.),
        -10.5 - 1.2*temple + 1.8*group - (descent - gate * 10.),
        10. + 3. * np.sin(phase - .85) + 2.4 * leader + scatter,
    ))
    control_a = roots + np.column_stack((
        -5. + 1.3 * curl - 1.5 * group, crest + 1.2 * group,
        17. + 2. * np.sin(phase),
    ))
    control_b = roots + np.column_stack((
        -14. + .09 * reach - 2. * group, crest * .8 - .33 * descent,
        18. + 2. * np.sin(phase - .45),
    ))
    t = np.linspace(0.0, 1.0, points.shape[1], dtype=np.float64)[None, :, None]
    one_minus_t = 1.0 - t
    arc = (one_minus_t ** 3 * roots[:, None, :]
           + 3.0 * one_minus_t ** 2 * t * control_a[:, None, :]
           + 3.0 * one_minus_t * t ** 2 * control_b[:, None, :]
           + t ** 3 * end[:, None, :])
    center = _crest_weight(x, back, controls)
    subwave = np.sin(.31 * x - .24 * back + .37 * phase)
    crest_progress = smooth((t[0, :, 0]) / .68)
    crest_weight = center[:, None] * crest_progress[None, :]
    arc[:, :, 1] += crest_weight * (
        controls["center_crest_up"] + controls["center_crest_wave"] * subwave[:, None]
    )
    arc[:, :, 2] += crest_weight * (
        controls["center_crest_z"] + .75 * controls["center_crest_wave"] * subwave[:, None]
    )
    crest_lift = np.maximum(0.0, arc[:, :, 1] - roots[:, None, 1])
    crest_limit = controls["center_crest_limit"]
    capped_lift = crest_limit * np.tanh(crest_lift / crest_limit)
    arc[:, :, 1] -= center[:, None] * (crest_lift - capped_lift)
    # The outer roll comes forward, fans to the side, then turns under.
    # A phase shared by neighbouring roots keeps the bends in broad families.
    v = t[0,:,0][None,:]
    outer = smooth((-x-10.)/16.) * smooth((back-54.)/16.)
    sweep = v + .08 * leader[:, None] * np.sin(np.pi*v)
    arc_wave = np.sin(2*np.pi*sweep) * np.sin(np.pi*v)
    arc[:, :, 0] += (2. + 8.2*outer + curl)[:, None] * arc_wave
    arc[:, :, 1] += (3.4 * leader)[:, None] * arc_wave
    arc[:, :, 1] -= (.30 * descent)[:, None] * smooth((v-.38)/.42) * (1.-smooth((v-.81)/.19))
    arc[:, :, 2] += (2.3 * group)[:, None] * np.sin(np.pi*v)**2
    _divided_sweep(arc, x, back, v[0], controls)
    blend = field[ids, None, None]
    bundle['width'][ids] *= 1. + .45 * gate * field[ids]
    bundle['shade'][ids] *= 1. + .20 * leader * field[ids]
    points[ids] += ((arc - points[ids]) * blend).astype(points.dtype)
    points[ids, 0] = roots.astype(points.dtype)


def _crest_weight(x, back, controls):
    def envelope(coord, bounds):
        low, peak, high = bounds
        return smooth((coord - low) / (peak - low)) * smooth((high - coord) / (high - peak))

    return envelope(x, controls['center_crest_x']) * envelope(back, controls['center_crest_back'])


def _buffer_center_crest(bundle, controls, field):
    """Keep returning crest fibers on a smooth positive scalp-normal offset."""
    paths = bundle["points"]
    x, back = scalp.chart(paths[:, 0].astype(np.float64))[0].T
    crest = _crest_weight(x, back, controls)
    ids = np.flatnonzero(crest > 1e-5)
    if not len(ids):
        return
    points = paths[ids].astype(np.float64)
    crest = crest[ids]
    uv = scalp.chart(points.reshape(-1, 3))[0]
    surface, normal = scalp.unchart(uv, field)
    surface = surface.reshape(points.shape)
    normal = normal.reshape(points.shape)
    clearance = np.sum((points - surface) * normal, axis=2)
    t = np.linspace(0.0, 1.0, points.shape[1])
    returning = smooth(t / .18)
    target = 8.0 * returning[None, :] * crest[:, None]
    deficit = target - clearance
    correction = .30 * np.logaddexp(0.0, deficit / .30)
    points += normal * correction[:, :, None]
    paths[ids, 1:] = points[:, 1:]


def _resample_oversize_segments(bundle, limit=11.8):
    """Arc-resample only strands containing a step above the drawing limit."""
    points = bundle["points"].astype(np.float64)
    steps = np.linalg.norm(np.diff(points, axis=1), axis=2)
    for strand in np.flatnonzero(np.any(steps > limit, axis=1)):
        path = points[strand]
        distance = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))))
        if distance[-1] <= 1e-9:
            continue
        samples = np.linspace(0.0, distance[-1], len(path))
        points[strand] = np.column_stack([
            np.interp(samples, distance, path[:, axis]) for axis in range(3)
        ])
        bundle['lift'][strand] = np.interp(samples, distance, bundle['lift'][strand])
    bundle["points"] = points.astype(np.float32)


def _sample_roots(vertices, faces, rng, rate):
    # Reuse the scalp envelope's validated pinna-excluding area sampler only.
    ids, bc, points, _margin = scalp.roots(vertices, faces, rng, rate)
    extra_ids, extra_bc, extra_points, extra_margin = scalp.roots(
        vertices, faces, rng, rate * .12
    )
    extra_uv = scalp.chart(extra_points)[0]
    extra_weight = _density_boost(extra_uv) - 1.0
    keep = rng.random(len(extra_ids)) < extra_weight / .20
    ids = np.concatenate((ids, extra_ids[keep]))
    bc = np.concatenate((bc, extra_bc[keep]))
    points = np.concatenate((points, extra_points[keep]))
    _margin = np.concatenate((_margin, extra_margin[keep]))
    return {"ids": ids, "bc": bc, "p": points, "margin":_margin}


def _density_boost(uv):
    """Weakly concentrate added roots at the viewer-left edge and forelock."""
    x, back = uv.T
    left = smooth((-x - 9.0) / 45.0) * smooth((back + 48.0) / 86.0)
    forelock = smooth((back - 28.0) / 31.0) * smooth((74.0 - np.abs(x)) / 34.0)
    boundary = .018 * np.sin(.061 * x + .043 * back) ** 2
    return 1.0 + .10 * left + .08 * forelock + boundary


def group_waves(bundle, spacing, attraction):
    # A hierarchy of Voronoi cells in scalp coordinates. Keep subgroups
    # separate at their tips, with the strongest cohesion at mid-shaft.
    from scipy.spatial import cKDTree
    q=bundle['points'];uv=scalp.chart(q[:,0])[0]
    _,leaders=np.unique(np.floor(uv/spacing),axis=0,return_index=True)
    distance,j=cKDTree(uv[leaders]).query(uv)
    guide=leaders[j];t=np.linspace(0,1,q.shape[1],dtype='f')
    envelope=smooth(t*3.8)*(1-.26*t**3)
    w=attraction*envelope[None,:]*smooth((q[:,0,1:2]-1590)/70)
    w*=np.exp(-.5*(distance[:,None]/spacing)**2)
    guide_delta=q[guide]-q
    w*=np.minimum(1,14/np.maximum(1,np.linalg.norm(guide_delta,axis=2)))
    q+=w[:,:,None]*guide_delta
    bundle['lift']+=w*(bundle['lift'][guide]-bundle['lift'])
    bundle['shade']*=.9+.22*np.sin(.23*uv[guide,0]+.27*uv[guide,1])


def _recover_guided_collisions(points, original_points, ids, bc, vertices, faces):
    """Recover crossed combed guides toward their preserved pre-comb paths."""
    from human_face import strand_mesh

    points = np.asarray(points, dtype=np.float32).copy()
    original_points = np.asarray(original_points, dtype=np.float32)
    crossed = strand_mesh.collision_mask(points, ids, bc, vertices, faces)
    # Batch each retry so we build one spatial index per pass, not per hair.
    pending = np.flatnonzero(crossed & np.any(points != original_points, axis=(1, 2)))
    for amount in (.5, .25, .125, 0.):
        if not len(pending):
            break
        natural = original_points[pending]
        trial = natural + amount * (points[pending] - natural)
        blocked = strand_mesh.collision_mask(trial, ids[pending], bc[pending], vertices, faces)
        accepted = pending[~blocked]
        points[accepted] = trial[~blocked]
        crossed[accepted] = False
        pending = pending[blocked]
    return points, crossed


def style(mesh: Path, rate=1.0, *, preset=COMMANDER, ear=None, guides=None):
    """Create a deterministic eight-array groom attached to ``mesh``.

    ``mesh`` is an NPZ containing ``trial_mm`` vertices and triangular
    ``faces``. ``rate`` scales area-sampled strand densities; ``preset`` selects
    character-independent groom controls from :data:`PRESETS`.
    """
    if not isinstance(mesh, (str, Path)):
        raise TypeError("mesh must be a pathlib.Path or path string")
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("rate must be positive and finite")
    if preset not in PRESETS:
        raise ValueError(f"unknown groom preset: {preset}")
    controls = PRESETS[preset]
    rng = np.random.default_rng(84953)
    with np.load(Path(mesh), allow_pickle=False) as archive:
        vertices, faces = archive["trial_mm"], archive["faces"]
    field = scalp.surface(vertices, faces)
    primary = _sample_roots(vertices, faces, rng, rate)
    wisps = _sample_roots(vertices, faces, rng, rate * .094)
    if not len(primary["p"]) or not len(wisps["p"]):
        raise ValueError("mesh and rate produced no scalp roots")
    # Layer two consists of tapered terminal wisps from the same field, attached
    # to valid source roots so every curve retains strict mesh provenance.
    tip_count = min(1300, max(500, round(len(wisps["p"]) * .12))) if rate >= .1 else max(1, round(len(wisps["p"]) * .12))
    tip_ids = rng.choice(len(wisps["p"]), size=tip_count, replace=len(wisps["p"]) < tip_count)
    tips = {key: value[tip_ids] for key, value in wisps.items()}
    bundles = [_build_layer(primary, scalp.chart(primary["p"])[0], field, controls, rng, 0),
               _build_layer(wisps, scalp.chart(wisps["p"])[0], field, controls, rng, 1),
               _build_layer(tips, scalp.chart(tips["p"])[0], field, controls, rng, 2)]
    for i,bundle in enumerate(bundles):
        group_waves(bundle, [3.9,7.8,4.0][i], [.34,.50,.20][i])
        _cohere_temple_tips(bundle, controls)
        _keep_above_scalp(bundle, field)
        if ear is not None:
            from . import hair_border, pinna
            hair_border.flow(bundle, lambda z: pinna.rim_height(z, ear))
        _buffer_center_crest(bundle, controls, field)
        original_points = None
        if guides is not None:
            from . import lock_flow
            original_points = bundle["points"].copy()
            bundle["points"] = lock_flow.comb(bundle["points"], guides)
        bundle["points"][:, :, 2] = np.clip(bundle["points"][:, :, 2], -79.6, 143.8)
        _resample_oversize_segments(bundle)
        if original_points is not None:
            original_bundle = {"points": original_points, "lift": bundle["lift"].copy()}
            original_bundle["points"][:, :, 2] = np.clip(
                original_bundle["points"][:, :, 2], -79.6, 143.8
            )
            _resample_oversize_segments(original_bundle)
            bundle["points"], rejected = _recover_guided_collisions(
                bundle["points"], original_bundle["points"], bundle["ids"],
                bundle["bc"], vertices, faces,
            )
            if np.any(rejected):
                bundles[i] = bundle = {key: value[~rejected] for key, value in bundle.items()}
        # Measure lift on the stored paths, including any arc resampling.
        samples = bundle['points'].reshape(-1, 3).astype(np.float64)
        base, normals = scalp.unchart(scalp.chart(samples)[0], field)
        bundle['lift'] = np.einsum('ij,ij->i', samples-base, normals).reshape(len(samples)//30,30).astype('f')
    result = {key: np.concatenate([bundle[key] for bundle in bundles]) for key in bundles[0]}
    # Reject an invalid guide as a unit. Never move a root or trim at the scalp.
    from human_face import strand_mesh
    if guides is None:
        crossed = strand_mesh.collision_mask(result['points'], result['ids'], result['bc'], vertices, faces)
        return {key: array[~crossed] for key, array in result.items()}
    else:
        result["width"] = strand_mesh.constrain_fiber_widths(
            result["points"], result["width"], vertices, faces)
    return result
