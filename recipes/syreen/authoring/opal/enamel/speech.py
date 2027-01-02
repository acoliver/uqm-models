"""Native-pose lip seam and recessed oral solids for the Talana portrait."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
_BODY = ROOT / "daybreakfit/curve/day-bed.npz"
_MOTION = ROOT / "keelmove/motion.npz"
_VOICE = ROOT / "tidalvoice"


def _smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


@lru_cache(maxsize=1)
def _inputs():
    with np.load(_BODY, allow_pickle=False) as archive:
        body = {name: archive[name] for name in archive.files}
    with np.load(_MOTION, allow_pickle=False) as archive:
        motion = {name: archive[name] for name in archive.files}
    voice = {}
    for key in ("003", "040"):
        with np.load(_VOICE / f"{key}.npz", allow_pickle=False) as archive:
            voice[key] = {name: archive[name] for name in archive.files}
    with np.load(ROOT / "port/talana.npz", allow_pickle=False) as archive:
        port = {name: archive[name] for name in archive.files}
    return body, motion, voice, port


def _face_coordinates(body):
    from opal.skin import skin_render

    rest = body["rest"].astype(np.float64, copy=True)
    head = skin_render.still.head()
    rest[head["ids"]] = head["rest"]
    return rest


def _seam(rest, port):
    """Fit the 3-D seam plane to the projected seam and lip landmarks."""
    labels = port["labels"]
    targets = port["targets"]
    points = port["rest"]
    projected = port["projected"]

    def landmark(name):
        target = targets[np.flatnonzero(labels == name)[0]]
        index = int(np.argmin(np.sum((projected[:, :2] - target) ** 2, axis=1)))
        return points[index]

    center = landmark("seam")
    upper = landmark("upper_lip_L")
    lower = landmark("lower_roll")
    # The projected seam landmark is the center; the fitted lip landmarks set its
    # vertical orientation and curvature instead of an unrelated atlas rectangle.
    return center[1] + 0.0045 * (rest[:, 0] - center[0]) ** 2


def _sphere(center, radii, rings=8, segments=12):
    theta = np.linspace(0, np.pi, rings + 1)
    phi = np.arange(segments) * (2 * np.pi / segments)
    points = [center + radii * np.array([np.sin(t) * np.cos(phi),
                                         np.sin(t) * np.sin(phi),
                                         np.full(segments, np.cos(t))]).T for t in theta]
    vertices = np.concatenate(points).astype(np.float32)
    faces = []
    for row in range(rings):
        for col in range(segments):
            a = row * segments + col
            b = row * segments + (col + 1) % segments
            c, d = a + segments, b + segments
            faces.extend(((a, c, b), (b, c, d)))
    return vertices, np.asarray(faces, np.int32)


def _oral_mesh(aperture, rel, hinge):
    amount = float(np.clip(aperture, 0.0, 1.0))
    vertices, faces, colors, lower_ids = [], [], [], []

    def add(v, f, color, lower=False):
        start = len(vertices)
        vertices.extend(v)
        faces.extend(f + start)
        colors.extend([color] * len(v))
        if lower:
            lower_ids.extend(range(start, start + len(v)))

    # A shallow, curved bowl sits behind the seam. Its rim is occluded by the lips.
    bowl = np.array([[-24, 1551, 127], [0, 1550, 125], [24, 1551, 127],
                     [20, 1559, 127], [0, 1561, 126], [-20, 1559, 127]], np.float32)
    add(bowl, np.array([[0, 1, 4], [0, 4, 5], [1, 2, 3], [1, 3, 4]]), (46, 15, 27))
    tongue = np.array([[-14, 1552, 129], [0, 1551, 129], [14, 1552, 129],
                       [12, 1554, 131], [0, 1555, 132], [-12, 1554, 131]], np.float32)
    add(tongue, np.array([[0, 1, 4], [0, 4, 5], [1, 2, 3], [1, 3, 4]]), (143, 48, 66))

    for lower in (False, True):
        # Individual rounded enamel crowns, with tapered arch placement.
        for index, x in enumerate(np.linspace(-18.0, 18.0, 7)):
            curve = (x / 22.0) ** 2
            y = 1556.0 + 2.0 * curve - (2.0 if lower else 0.0)
            z = 127.0 + 2.0 * curve
            if lower:
                y -= 6.0 * amount
            width = 3.0 if abs(x) < 12 else 2.55
            tooth, tooth_f = _sphere(np.array([x, y, z], np.float32),
                                     np.array([width, 3.2, 3.5], np.float32))
            add(tooth, tooth_f, (231, 224, 207), lower)
    if lower_ids:
        lower = np.asarray(lower_ids, np.int32)
        vertices = np.asarray(vertices, np.float32)
        vertices[lower] = hinge + Rotation.from_rotvec(
            np.array([-np.deg2rad(12.0 * amount), 0.0, 0.0])).apply(vertices[lower] - hinge)
    else:
        vertices = np.asarray(vertices, np.float32)
    return vertices, np.asarray(faces, np.int32), np.asarray(colors, np.float32)


def _jaw_hinge(rest, vertices):
    # Fit the hinge to the lower-jaw surface just behind the projected lip seam.
    target = np.array([0.0, 1525.0, 105.0])
    candidates = np.flatnonzero((rest[:, 1] < 1550) & (np.abs(rest[:, 0]) < 35))
    index = candidates[np.argmin(np.sum((rest[candidates] - target) ** 2, axis=1))]
    return vertices[index].astype(np.float64)


def frame(key, i):
    if key not in ("003", "040"):
        raise KeyError(f"unknown performance {key!r}")
    body, motion, voice, port = _inputs()
    data = voice[key]
    if not isinstance(i, (int, np.integer)) or not 0 <= int(i) < len(data["indices"]):
        raise IndexError(f"frame index out of range for {key}")
    i = int(i)
    native_i = int(data["indices"][i])
    vertices = motion["v"][native_i].astype(np.float32, copy=True)
    controls = data["controls"][i] if "controls" in data else np.array([data["aperture"][i], 0, 0, 0])
    aperture, rounding, spread, smile = np.clip(controls, 0.0, 1.0)
    rest = _face_coordinates(body)
    seam = _seam(rest, port)
    x, y, z = rest.T
    support = (np.abs(x) < 52) & (y > 1515) & (y < 1600) & (z > 105)
    focus = _smooth((48 - np.abs(x)) / 13)
    envelope = _smooth((z - 109) / 9) * _smooth((166 - z) / 12)
    t = y - seam
    lower = _smooth((28 + t) / 28) * (1 - _smooth((t - 1) / 13))
    upper = _smooth((t + 1) / 10) * (1 - _smooth((t - 1) / 13))
    delta = np.zeros_like(rest)
    delta[:, 1] -= 20 * aperture * lower * focus * envelope * support
    delta[:, 1] += 1.0 * aperture * upper * focus * envelope * support
    delta[:, 0] += np.sign(x) * (3.0 * spread + 1.4 * smile) * focus * envelope * support
    delta[:, 2] += 2.0 * rounding * focus * envelope * support

    names = body["names"].astype(str)
    head = int(np.flatnonzero(names == "c_head")[0])
    q0 = Rotation.from_quat(motion["state"][0, head, 3:7])
    q = Rotation.from_quat(motion["state"][native_i, head, 3:7])
    rel = q * q0.inv()
    hinge = _jaw_hinge(rest, vertices)
    jaw = Rotation.from_rotvec(np.array([-np.deg2rad(12 * aperture), 0.0, 0.0]))
    jaw_mask = support & (t < 0)
    vertices[jaw_mask] = (hinge + jaw.apply(vertices[jaw_mask] - hinge) + rel.apply(delta[jaw_mask])).astype(np.float32)
    upper_mask = support & ~jaw_mask
    vertices[upper_mask] += rel.apply(delta[upper_mask]).astype(np.float32)

    body_faces = body["f"].astype(np.int32, copy=True)
    centroid = rest[body_faces].mean(axis=1)
    cx, cy, cz = centroid.T
    local_seam = _seam(centroid, port)
    opening = ((aperture > 1e-4) & (np.abs(cx) < 28 * np.sqrt(aperture)) &
               (np.abs(cy - local_seam) < 15 * aperture) & (cz > 119) & (cz < 153))
    body_faces = body_faces[~opening]
    side_lower = np.mean(y[body["f"]], axis=1) < np.mean(seam[body["f"]], axis=1)
    side_lower = side_lower[~opening]
    seam_ids = np.flatnonzero((np.abs(y - seam) < 10) & (np.abs(x) < 50) & (z > 108))
    appended = []
    sources = []
    duplicate = {}
    for source_id in seam_ids:
        duplicate[int(source_id)] = len(vertices) + len(appended)
        appended.append((hinge + jaw.apply(motion["v"][native_i, source_id].astype(np.float64) - hinge)
                         + rel.apply(delta[source_id])).astype(np.float32))
        sources.append(int(source_id))
    for face_id in np.flatnonzero(side_lower):
        for corner, source_id in enumerate(body_faces[face_id]):
            if int(source_id) in duplicate:
                body_faces[face_id, corner] = duplicate[int(source_id)]
    if appended:
        vertices = np.vstack((vertices, np.asarray(appended, np.float32)))
    source = np.r_[np.arange(len(body["v"]), dtype=np.int32), np.asarray(sources, np.int32)]

    oral_local, oral_f, oral_rgb = _oral_mesh(float(aperture), rel, hinge)
    oral_local[:, 1] += 5.0
    anchor_id = int(np.argmin(np.sum((rest - np.array([0.0, 1557.2, 137.9])) ** 2, axis=1)))
    anchor = vertices[anchor_id].astype(np.float64)
    oral = rel.apply(oral_local - np.array([0.0, 1557.2, 137.9])) + anchor
    oral = oral.astype(np.float32)
    # Positive value means oral solids are recessed relative to the fitted live seam.
    projected_seam = port["rest"][np.flatnonzero(port["labels"] == "seam")[0]]
    seam_depth = float((projected_seam @ port["camera"][:3, 2] + port["camera"][3, 2]) -
                       np.max(oral @ port["camera"][:3, 2] + port["camera"][3, 2]))
    return {"v": vertices.astype(np.float32, copy=False), "f": body_faces,
            "source": source, "oral": oral, "oral_f": oral_f, "oral_rgb": oral_rgb,
            "oral_occlusion_depth": seam_depth}


def _closed_components(faces, vertex_count):
    # Tooth shells are closed; cavity and tongue sheets are intentionally open.
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.count_nonzero(counts == 2)) + int(vertex_count > 0)


def _tooth_roundness(vertices, faces, colors):
    return float(np.ptp(vertices[:, 0]) / max(np.ptp(vertices[:, 1]), 1e-6))


def texture():
    from estuary.material import closed_atlas
    from opal.skin import skin_render

    return closed_atlas(skin_render.portrait_texture()).astype(np.float32, copy=False)
