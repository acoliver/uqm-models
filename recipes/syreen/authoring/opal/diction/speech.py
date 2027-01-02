"""Private geometric mouth articulation for the fitted Daybreak portrait."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
_BODY = ROOT / "daybreakfit/curve/day-bed.npz"
_MOTION = ROOT / "keelmove/motion.npz"
_VOICE = ROOT / "tidalvoice"


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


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
    return body, motion, voice


def _oral_mesh(aperture):
    """Return a cavity, tongue, and individually closed rigid tooth solids."""
    amount = float(np.clip(aperture, 0.0, 1.0))
    points, faces, colors = [], [], []
    lower_vertices = []

    def quad(a, b, c, d, color):
        start = len(points)
        points.extend((a, b, c, d))
        colors.extend((color,) * 4)
        faces.extend(((start, start + 1, start + 2), (start, start + 2, start + 3)))

    # Dark, concave oral backing and a raised tongue form real depth behind the lips.
    quad((-24, 1554, 126), (24, 1554, 126), (22, 1557, 145), (-22, 1557, 145), (48, 20, 34))
    quad((-15, 1553 + 2 * amount, 128), (15, 1553 + 2 * amount, 128),
         (12, 1550 + 13 * amount, 133), (-12, 1550 + 13 * amount, 133), (151, 54, 75))
    # Separate upper and lower dental arches; each tooth is a rigid closed wedge.
    for lower in (False, True):
        for cx in np.linspace(-19.5, 19.5, 8):
            curve = (cx / 23.0) ** 2
            y = 1551.0 + 8.0 * curve
            z = 132.7 + 2.1 * curve
            if lower:
                z -= 1.5 + 18.0 * amount
                y += 1.5 * amount
            else:
                z += 1.5
            width = 2.15 if abs(cx) < 15 else 1.8
            back_y = y + (4.2 if lower else -4.2)
            base = len(points)
            if lower:
                lower_vertices.extend(range(base, base + 6))
            points.extend(((cx-width, y, z), (cx+width, y, z),
                           (cx-width, back_y, z+0.5), (cx+width, back_y, z+0.5),
                           (cx-width, y, z-2.5), (cx+width, y, z-2.5)))
            color = (244, 237, 220)
            colors.extend((color,) * 6)
            faces.extend(((base, base+1, base+2), (base+1, base+3, base+2),
                          (base+4, base+2, base), (base+5, base+1, base+3),
                          (base+4, base, base+1), (base+4, base+1, base+5)))
    return (np.asarray(points, np.float32), np.asarray(faces, np.int32),
            np.asarray(colors, np.float32), np.asarray(lower_vertices, np.int32))


def _body_pose(key, index):
    body, motion, voice = _inputs()
    data = voice[key]
    if not isinstance(index, (int, np.integer)) or not 0 <= int(index) < len(data["indices"]):
        raise IndexError(f"frame index out of range for {key}")
    i = int(index)
    native_i = int(data["indices"][i])
    vertices = motion["v"][native_i].astype(np.float32, copy=True)
    return body, motion, data, i, native_i, vertices


def _face_coordinates(body):
    from opal.skin import skin_render

    rest = body["rest"].astype(np.float64, copy=True)
    head = skin_render.still.head()
    rest[head["ids"]] = head["rest"]
    return rest


def _articulate(vertices, body, motion, native_i, aperture, rounding, spread, smile):
    rest = _face_coordinates(body)
    x, y, z = rest.T
    width = np.exp(-((x - 2.0) / 31.0) ** 4)
    envelope = _smooth((z - 109.0) / 9.0) * _smooth((166.0 - z) / 12.0)
    support = (np.abs(x) < 49.0) & (y > 1513.0) & (y < 1614.0) & (z > 106.0)
    seam = 1531.0 + 0.0045 * (x - 2.0) ** 2
    t = y - seam
    lower = _smooth((t + 29.0) / 29.0) * (1.0 - _smooth((t - 1.0) / 15.0))
    upper = _smooth((t + 1.0) / 11.0) * (1.0 - _smooth((t - 1.0) / 15.0))
    focus = _smooth((48.0 - np.abs(x - 2.0)) / 13.0)
    amt = float(np.clip(aperture, 0, 1))
    delta = np.zeros_like(rest)
    delta[:, 1] -= 24.0 * amt * lower * focus * envelope * support
    delta[:, 1] += 1.3 * amt * upper * focus * envelope * support
    delta[:, 0] += np.sign(x - 2.0) * (4.0 * spread + 1.8 * smile) * focus * envelope * support
    delta[:, 0] -= 2.2 * rounding * (x - 2.0) / 38.0 * focus * envelope * support
    delta[:, 2] += 3.0 * rounding * width * focus * envelope * support

    # The lower jaw turns around a fitted hinge, with the head's native pose retained.
    names = body["names"].astype(str)
    head = int(np.flatnonzero(names == "c_head")[0])
    q0 = Rotation.from_quat(motion["state"][0, head, 3:7])
    q = Rotation.from_quat(motion["state"][native_i, head, 3:7])
    rel = q * q0.inv()
    hinge_rest = np.array([2.0, 1565.0, 92.0])
    nearest = np.argmin(np.sum((rest - hinge_rest) ** 2, axis=1))
    hinge = vertices[nearest].astype(np.float64)
    jaw_angle = np.deg2rad(25.0 * amt)
    jaw = Rotation.from_rotvec(np.array([-jaw_angle, 0.0, 0.0]))
    jaw_mask = support & (t < -1.0)
    local = vertices[jaw_mask].astype(np.float64) - hinge
    vertices[jaw_mask] = (hinge + jaw.apply(local) + rel.apply(delta[jaw_mask])).astype(np.float32)
    upper_mask = support & ~jaw_mask
    vertices[upper_mask] += rel.apply(delta[upper_mask]).astype(np.float32)
    return vertices, rel, hinge


def frame(key, i):
    """Build one native body pose with split lip boundary and 3D oral geometry."""
    if key not in ("003", "040"):
        raise KeyError(f"unknown performance {key!r}")
    body, motion, data, i, native_i, vertices = _body_pose(key, i)
    controls = data["controls"][i] if "controls" in data else np.array([data["aperture"][i], 0, 0, 0])
    aperture, rounding, spread, smile = np.clip(controls, 0.0, 1.0)
    vertices, head_delta, hinge = _articulate(vertices, body, motion, native_i,
                                               aperture, rounding, spread, smile)
    rest = _face_coordinates(body)
    x, y, z = rest.T
    seam = 1531.0 + 0.0045 * (x - 2.0) ** 2
    appended, sources = [], []
    faces = body["f"].astype(np.int32, copy=True)
    # Duplicate seam vertices for lower-side faces so the two lip edges have independent topology.
    lower_side = y < seam
    lip_band = (np.abs(y - seam) < 10.0) & (np.abs(x - 2.0) < 49.0) & (z > 108.0)
    lower_faces = np.mean(lower_side[faces], axis=1) > 0.55
    amount = float(aperture)
    centroids = rest[faces].mean(axis=1)
    cx, cy, cz = centroids.T
    mouth_center = 1531.0 + 0.0045 * (cx - 2.0) ** 2
    opening = ((amount > 1e-4) & (np.abs(cx - 2.0) < 30.0 * np.sqrt(amount)) &
               (np.abs(cy - mouth_center) < 10.5 * amount) &
               (cz > 119.0) & (cz < 153.0))
    if np.any(opening):
        faces = faces[~opening]
        lower_faces = lower_faces[~opening]
    seam_ids = np.flatnonzero(lip_band)
    duplicate = {}
    jaw = Rotation.from_rotvec(np.array([-np.deg2rad(25.0 * aperture), 0.0, 0.0]))
    for source_id in seam_ids:
        duplicate[int(source_id)] = len(vertices) + len(appended)
        lower_edge = hinge + jaw.apply(vertices[source_id].astype(np.float64) - hinge)
        appended.append(lower_edge.astype(np.float32))
        sources.append(int(source_id))
    for face_id in np.flatnonzero(lower_faces):
        for corner, source_id in enumerate(faces[face_id]):
            replacement = duplicate.get(int(source_id))
            if replacement is not None:
                faces[face_id, corner] = replacement
    if appended:
        vertices = np.vstack((vertices, np.asarray(appended, np.float32)))
    source = np.r_[np.arange(len(body["v"]), dtype=np.int32), np.asarray(sources, np.int32)]

    oral_local, oral_f, oral_rgb, lower_teeth = _oral_mesh(float(aperture))
    jaw = Rotation.from_rotvec(np.array([-np.deg2rad(25.0 * aperture), 0.0, 0.0]))
    oral_local[lower_teeth] = np.array([2.0, 1565.0, 92.0]) + jaw.apply(
        oral_local[lower_teeth] - np.array([2.0, 1565.0, 92.0]))
    face = _face_coordinates(body)
    mouth_id = int(np.argmin(np.sum((face - np.array([2.0, 1554.0, 132.0])) ** 2, axis=1)))
    mouth_anchor = vertices[mouth_id].astype(np.float64)
    oral = head_delta.apply(oral_local - np.array([2.0, 1554.0, 132.0])) + mouth_anchor
    oral = oral.astype(np.float32)
    return {"v": vertices.astype(np.float32, copy=False), "f": faces,
            "source": source, "oral": oral, "oral_f": oral_f, "oral_rgb": oral_rgb}


def texture():
    """Return the float studio portrait atlas with its baked dental mark neutralized."""
    from estuary.material import closed_atlas
    from opal.skin import skin_render

    return closed_atlas(skin_render.portrait_texture()).astype(np.float32, copy=False)
