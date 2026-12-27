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
        "wave_front": 4.4,
        "wave_side": 2.7,
        "wave_crown": 2.5,
        "lift_front": 16.5,
        "lift_crown": 15.2,
        "lift_side": 4.5,
        "lift_nape": 2.3,
    },
}

smooth = scalp.smooth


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
    modulation = (
        0.12 * np.sin(back * 0.043 + x * 0.019)
        + 0.07 * np.sin(x * 0.061 - back * 0.027)
    )
    dx = controls["front_sweep"] * front + controls["side_flow"] * across * side
    dx += modulation * (0.36 + 0.64 * crown)
    dy = controls["backward"] * (0.47 + 0.53 * front)
    dy += 0.15 * np.sin(x * 0.038 + back * 0.029) * crown
    dy += 0.12 * scalp.smooth((-back - 20.0) / 35.0)
    # On a polar chart a constant X drift slopes down over the ear. Blend
    # toward a path of constant latitude, then spiral toward the nape.
    radius = np.hypot(x, back) + 1e-6
    temple = smooth((abs(x) - 39) / 54) * smooth((back + 129) / 85)
    slope = (
        0.47 * np.sin(0.066 * radius + 0.069 * back)
        + 0.13
        - 0.54 * smooth((-back - 5) / 63)
        - 0.94 * smooth((radius - 131) / 50)
    )
    dx = dx * (1 - temple) + temple * np.sign(x) * (back - slope * abs(x)) / radius
    dy = dy * (1 - temple) - temple * (abs(x) + slope * back) / radius
    crown_turn = smooth((-back - 22) / 73)
    dx += crown_turn * (-0.31 + 0.48 * np.sin(0.053 * back + 0.019 * x))
    return _unit(np.column_stack((dx, dy)))


def _wave_amplitude(uv, controls):
    """Blend broad wave amplitude across the forelock, sides, and crown."""
    x, back = uv.T
    front = smooth((back - 35.0) / 38.0) * smooth((100.0 - np.abs(x)) / 50.0)
    side = smooth((np.abs(x) - 37.0) / 56.0)
    crown = np.maximum(0.0, 1.0 - np.maximum(front, side))
    weights = np.column_stack((front, side, crown))
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)
    amplitudes = np.array([
        controls["wave_front"],
        controls["wave_side"],
        controls["wave_crown"],
    ])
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
    frequency = (2.0 * np.pi * (1.05 + 0.22 * np.sin(phase)))[:, None]
    amplitude = _wave_amplitude(roots_uv, controls)
    wave = np.sin(phase[:, None] + t * frequency * 0.72)
    wave += 0.20 * np.sin(phase[:, None] * 0.61 - t * 1.55)
    wave *= amplitude[:, None] * (0.78 + 0.16 * np.sin(phase))[:, None]
    # Offset follows the field normal and fades gently at each tapered tip.
    for index in range(30):
        tangent = _field(pos[:, index], controls)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        pos[:, index] += normal * (wave[:, index] * np.sin(np.pi * t[:, index]))[:, None]
    return pos


def _build_layer(roots, root_uv, field, controls, rng, layer):
    count = len(roots["p"])
    x, back = root_uv.T
    radius = np.hypot(x, back)
    top = smooth((roots["p"][:, 1] - 1624) / 60)
    edge = smooth((roots["margin"] + 4) / 22)
    front_zone = smooth((back - 28) / 48) * smooth((98 - abs(x)) / 50)
    side = smooth((abs(x) - 37) / 56)
    length = controls["length_crown"] + side * (
        controls["length_side"] - controls["length_crown"]
    )
    length += front_zone * (controls["length_front"] - length)
    bend = 0.12 * x + 0.18 * back + 0.95 * np.sin(0.087 * x - 0.06 * back)
    route_length = (
        controls["length_nape"] * (1 - top) + top * length
    ) * (
        0.86 + 0.13 * np.sin(0.14 * x + 0.28 * back) + rng.normal(0, 0.044, count)
    ) * (0.6 + 0.4 * edge)
    route_length *= 1 - 0.55 * smooth((-back - 93) / 116)
    phase = (
        0.17 * radius
        + 0.085 * x
        + 1.8 * np.sin(0.08 * x + 0.097 * back)
        + 0.9 * np.sin(bend)
        + rng.normal(0, 0.15, count)
    )
    paths_uv = _integrate(root_uv, route_length, phase, controls)
    # Below the ear, transition from swept sides to a natural short fall.
    low = smooth((1637 - roots["p"][:, 1]) / 46)
    tail = root_uv / np.maximum(1.0, radius[:, None])
    target = root_uv[:, None, :] + tail[:, None, :] * np.linspace(0, 40, 30)[None, :, None]
    paths_uv += low[:, None, None] * (target - paths_uv)
    t = np.linspace(0, 1, 30)[None, :]
    # A broad forward roll leaves the part before folding over the hairline.
    fore = (
        front_zone
        * smooth((back - 39) / 27)
        * smooth((controls["part_x"] + 12 - x) / 23)
    )
    roll = np.sin(np.pi * t**0.82) * (0.8 + 0.2 * np.cos(phase[:, None] + 3 * t))
    paths_uv[:, :, 1] += fore[:, None] * roll * (16 + 18 * layer)
    paths_uv[:, :, 0] -= fore[:, None] * roll * (18 + 5 * layer)
    flattened = paths_uv.reshape(-1, 2)
    scalp_points, normal = scalp.unchart(flattened, field)
    scalp_points = scalp_points.reshape(count, 30, 3)
    normal = normal.reshape(count, 30, 3)
    root_position = roots["p"]
    # Attach exactly to mesh barycentrics, then blend onto the interpolated
    # scalp envelope over the first two samples to avoid seams at the roots.
    delta = root_position - scalp_points[:, 0]
    blend = np.array([1.0, 0.42, 0.12] + [0.0] * 27)[None, :, None]
    region = (1 - side) * controls["lift_crown"] + side * controls["lift_side"]
    region = region * (1 - front_zone) + controls["lift_front"] * front_zone
    peak = (
        (1 - top) * controls["lift_nape"] + top * region
    ) * (0.63 + 0.37 * edge) * (
        1 + 0.23 * np.cos(phase) + 0.14 * np.sin(bend) + rng.normal(0, 0.032, count)
    )
    peak *= [0.54, 1.05, 1.12][layer]
    ridge = np.sin(phase[:, None] + t * 3.8) + 0.18 * np.sin(2 * phase[:, None] - t * 5.0)
    lift = (
        peak[:, None] * (np.sin(np.pi * t**0.78) * 0.90 + 0.18 * t)
        + _wave_amplitude(root_uv, controls)[:, None] * ridge * np.sin(np.pi * t) * 0.42
    )
    lift += fore[:, None] * roll * (3 + 4 * layer)
    # Continuous saturation in the radial direction leaves a rounded arc.
    room = np.minimum(
        (1750.8 - scalp_points[:, :, 1]) / np.maximum(0.01, normal[:, :, 1]),
        (84.3 - abs(scalp_points[:, :, 0])) / np.maximum(0.01, abs(normal[:, :, 0])),
    )
    room = np.minimum(
        room,
        (79.6 + scalp_points[:, :, 2]) / np.maximum(0.01, -normal[:, :, 2]),
    )
    room = np.minimum(
        room,
        (143.8 - scalp_points[:, :, 2]) / np.maximum(0.01, normal[:, :, 2]),
    )
    room = np.maximum(0.1, room)
    lift = np.maximum(0, lift)
    lift = np.minimum(lift, room * 0.63) + room * 0.37 * np.tanh(
        np.maximum(0, lift - 0.63 * room) / (0.37 * room)
    )
    points = scalp_points + normal * lift[:, :, None] + delta[:, None, :] * blend
    points[:, 0] = root_position
    width = (
        rng.uniform(0.102, 0.178, count)
        * [1, 0.73, 0.33][layer]
        * (0.32 + 0.68 * edge)
        * (0.30 + 0.70 * smooth((root_position[:, 1] - 1590) / 55))
    )
    shade = rng.uniform(0.78, 1.13, count) * (
        1 + 0.14 * np.sin(phase) + 0.1 * np.cos(0.09 * x - 0.15 * back)
    )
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


def _sample_roots(vertices, faces, rng, rate):
    # Reuse the scalp envelope's validated pinna-excluding area sampler only.
    ids, bc, points, margin = scalp.roots(vertices, faces, rng, rate)
    return {"ids": ids, "bc": bc, "p": points, "margin": margin}


def group_waves(bundle, spacing, attraction):
    # A hierarchy of Voronoi cells in scalp coordinates. Keep subgroups
    # separate at their tips, with the strongest cohesion at mid-shaft.
    from scipy.spatial import cKDTree

    points = bundle["points"]
    uv = scalp.chart(points[:, 0])[0]
    _, leaders = np.unique(np.floor(uv / spacing), axis=0, return_index=True)
    distance, nearest = cKDTree(uv[leaders]).query(uv)
    guide = leaders[nearest]
    t = np.linspace(0, 1, points.shape[1], dtype="f")
    envelope = smooth(t * 3.8) * (1 - 0.26 * t**3)
    weight = attraction * envelope[None, :] * smooth((points[:, 0, 1:2] - 1590) / 70)
    weight *= np.exp(-0.5 * (distance[:, None] / spacing) ** 2)
    guide_delta = points[guide] - points
    weight *= np.minimum(1, 14 / np.maximum(1, np.linalg.norm(guide_delta, axis=2)))
    points += weight[:, :, None] * guide_delta
    bundle["lift"] += weight * (bundle["lift"][guide] - bundle["lift"])
    bundle["shade"] *= 0.9 + 0.22 * np.sin(0.23 * uv[guide, 0] + 0.27 * uv[guide, 1])


def style(mesh_path):
    """Create a deterministic Commander Carriage groom for an NPZ mesh.

    The archive must contain ``trial_mm`` vertices and triangular ``faces``.
    Returned strand roots retain their source triangle IDs and barycentrics.
    """
    if not isinstance(mesh_path, (str, Path)):
        raise TypeError("mesh_path must be a pathlib.Path or path string")
    rate = 1.0
    controls = PRESETS[COMMANDER]
    rng = np.random.default_rng(84953)
    with np.load(Path(mesh_path), allow_pickle=False) as archive:
        required = {"trial_mm", "faces"}
        if not required.issubset(archive.files):
            raise ValueError("mesh archive must contain trial_mm and faces")
        vertices, faces = archive["trial_mm"], archive["faces"]
    scalp_field = scalp.surface(vertices, faces)
    primary = _sample_roots(vertices, faces, rng, rate)
    wisps = _sample_roots(vertices, faces, rng, rate * 0.094)
    if not len(primary["p"]) or not len(wisps["p"]):
        raise ValueError("mesh and rate produced no scalp roots")
    # Layer two consists of tapered terminal wisps from the same field, attached
    # to valid source roots so every curve retains strict mesh provenance.
    tip_count = (
        min(1300, max(500, round(len(wisps["p"]) * 0.12)))
        if rate >= 0.1
        else max(1, round(len(wisps["p"]) * 0.12))
    )
    tip_ids = rng.choice(
        len(wisps["p"]),
        size=tip_count,
        replace=len(wisps["p"]) < tip_count,
    )
    tips = {key: value[tip_ids] for key, value in wisps.items()}
    bundles = [
        _build_layer(
            primary,
            scalp.chart(primary["p"])[0],
            scalp_field,
            controls,
            rng,
            0,
        ),
        _build_layer(
            wisps,
            scalp.chart(wisps["p"])[0],
            scalp_field,
            controls,
            rng,
            1,
        ),
        _build_layer(
            tips,
            scalp.chart(tips["p"])[0],
            scalp_field,
            controls,
            rng,
            2,
        ),
    ]
    for index, bundle in enumerate(bundles):
        group_waves(bundle, [3.9, 7.8, 4.0][index], [0.49, 0.72, 0.28][index])
    return {
        key: np.concatenate([bundle[key] for bundle in bundles], axis=0)
        for key in bundles[0]
    }
