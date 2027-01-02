"""Barycentric subdivision and articulation of the fitted studio lip seam."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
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
    with np.load(ROOT / "port/talana.npz", allow_pickle=False) as archive:
        port = {name: archive[name] for name in archive.files}
    return body, motion, voice, port


def _face_map(port, count):
    uv = np.zeros((count, 2), dtype=np.float64)
    mask = np.zeros(count, dtype=np.float64)
    uv[port["ids"]] = port["projected"][:, :2]
    mask[port["ids"]] = 1.0
    return uv, mask


_X = np.array([180, 220, 260, 320, 380, 440, 520, 580, 630, 670, 700]) / 2 + 553
_TOP = np.array([267, 280, 281, 270, 261, 256, 244, 239, 228, 211, 195]) / 2 + 610
_BOTTOM = np.array([267, 287, 300, 307, 315, 320, 304, 286, 258, 218, 195]) / 2 + 610
_TOP_CURVE = PchipInterpolator(_X, _TOP)
_BOTTOM_CURVE = PchipInterpolator(_X, _BOTTOM)


def _seam_y(x):
    x = np.clip(x, _X[0], _X[-1])
    return _TOP_CURVE(x) * .59 + _BOTTOM_CURVE(x) * .41


def _clip(poly, values, keep_positive):
    out = []
    for i, a in enumerate(poly):
        b = poly[(i + 1) % len(poly)]
        da, db = values[i], values[(i + 1) % len(poly)]
        ina = da >= 0 if keep_positive else da <= 0
        inb = db >= 0 if keep_positive else db <= 0
        if ina:
            out.append(a)
        if ina != inb:
            mix = da / (da - db)
            out.append(a * (1 - mix) + b * mix)
    return out


def _stencil(weights, source_face):
    return np.asarray(source_face, np.int32), np.asarray(weights, np.float32)


def _triangulate(poly):
    return [(0, i, i + 1) for i in range(1, len(poly) - 1)]


def _oral_mesh(amount, anchor, rel, depth_axis):
    # Oral sheets and individual ellipsoidal teeth stay behind the fitted contour.
    vertices, faces, colors = [], [], []

    def add(points, triangles, rgb):
        start = len(vertices)
        vertices.extend(points)
        faces.extend(np.asarray(triangles, np.int32) + start)
        colors.extend([rgb] * len(points))

    # Local mouth center is anchored to the fitted native face; the cavity is 7 mm recessed.
    center = anchor - depth_axis * 7.0
    add(center + np.array([[-22, -2, 0], [22, -2, 0], [20, 7, 0], [-20, 7, 0]], np.float32),
        [[0, 1, 2], [0, 2, 3]], (42, 13, 25))
    add(center + np.array([[-13, 1, 1], [13, 1, 1], [10, 5, 3], [-10, 5, 3]], np.float32),
        [[0, 1, 2], [0, 2, 3]], (151, 48, 67))
    for jaw in (False, True):
        for x in np.linspace(-17, 17, 7):
            y = -2.0 + 2.0 * (x / 20) ** 2 + (4.0 if jaw else -1.0)
            z = 3.0 + 1.3 * (x / 20) ** 2 + (amount * -9 if jaw else 0)
            phi = np.linspace(0, 2 * np.pi, 9, endpoint=False)
            ring = np.column_stack((x + 2.4 * np.cos(phi), y + 1.6 * np.sin(phi), np.full(len(phi), z)))
            tip = np.array([[x, y - .2, z + 3.2]])
            pts = np.vstack((ring, tip)) + center
            tris = [[i, (i + 1) % len(phi), len(phi)] for i in range(len(phi))]
            add(pts, tris, (230, 222, 204))
    local = np.asarray(vertices, np.float32)
    # Lower teeth move as a rigid arch around the same jaw hinge.
    split = 8 + 7 * 10
    hinge = center + np.array([0, 15, -20], np.float32)
    jaw_rotation = Rotation.from_rotvec(np.array([-np.deg2rad(18 * amount), 0, 0]))
    local[split:] = hinge + jaw_rotation.apply(local[split:] - hinge)
    transformed = rel.apply(local - center) + center
    return transformed.astype(np.float32), np.asarray(faces, np.int32), np.asarray(colors, np.float32)


def frame(key, i):
    if key not in ("003", "040"):
        raise KeyError(f"unknown performance {key!r}")
    body, motion, voice, port = _inputs()
    data = voice[key]
    if not isinstance(i, (int, np.integer)) or not 0 <= int(i) < len(data["indices"]):
        raise IndexError(f"frame index out of range for {key}")
    native_i = int(data["indices"][int(i)])
    pose = motion["v"][native_i].astype(np.float64)
    uv, mapped = _face_map(port, len(pose))
    faces = body["f"].astype(np.int32)
    controls = data["controls"][int(i)] if "controls" in data else np.array([data["aperture"][int(i)], 0, 0])
    amount = float(np.clip(controls[0], 0, 1))
    names = body["names"].astype(str)
    head = int(np.flatnonzero(names == "c_head")[0])
    q0 = Rotation.from_quat(motion["state"][0, head, 3:7])
    q = Rotation.from_quat(motion["state"][native_i, head, 3:7])
    rel = q * q0.inv()
    hinge = pose[int(np.argmin(np.sum((body["rest"] - [0, 1530, 100]) ** 2, axis=1)))]
    jaw = Rotation.from_rotvec(np.array([-np.deg2rad(18 * amount), 0, 0]))

    out_v, out_ids, out_weights, out_f = [], [], [], []
    face_ranges = []
    for face_id, tri in enumerate(faces):
        tri_uv = uv[tri]
        mapped_tri = mapped[tri].min() > 0
        if not mapped_tri or not (np.min(tri_uv[:, 0]) < _X[-1] and np.max(tri_uv[:, 0]) > _X[0]):
            polys = [(np.eye(3), False)]
        else:
            d = tri_uv[:, 1] - _seam_y(tri_uv[:, 0])
            if np.min(d) >= 0 or np.max(d) <= 0:
                polys = [(np.eye(3), bool(np.mean(d) < 0))]
            else:
                upper = _clip([np.eye(3)[j] for j in range(3)], list(d), True)
                lower = _clip([np.eye(3)[j] for j in range(3)], list(d), False)
                polys = [(np.asarray(p), side) for p, side in ((upper, False), (lower, True)) if len(p) >= 3]
        for poly, lower_side in polys:
            start = len(out_v)
            for bary in poly:
                point = bary @ pose[tri]
                if mapped_tri and _X[0] <= bary @ tri_uv[:, 0] <= _X[-1] and abs(bary @ (tri_uv[:, 1] - _seam_y(tri_uv[:, 0]))) < 1e-4:
                    xuv = float(bary @ tri_uv[:, 0])
                    fade = _smooth(min(xuv - _X[0], _X[-1] - xuv) / 24.0)
                    if lower_side:
                        point = hinge + jaw.apply(point - hinge)
                        point += np.array([0, -22 * amount * fade, 0])
                    else:
                        point += np.array([0, 2.0 * amount * fade, 0])
                elif mapped_tri and _X[0] <= bary @ tri_uv[:, 0] <= _X[-1]:
                    distance = float(bary @ tri_uv[:, 1] - _seam_y(bary @ tri_uv[:, 0]))
                    if abs(distance) < 20 and lower_side:
                        weight = amount * _smooth((20 - abs(distance)) / 20)
                        point = hinge + jaw.apply(point - hinge) * weight + point * (1 - weight)
                out_v.append(point)
                source_ids, source_weights = _stencil(bary, tri)
                out_ids.append(source_ids)
                out_weights.append(source_weights)
            for corners in _triangulate(poly):
                out_f.append([start + c for c in corners])
            face_ranges.append((face_id, start, len(poly)))
    out_v = np.asarray(out_v, np.float32)
    # Exact corner taper: no seam displacement beyond x=643..903, and fade reaches zero there.
    depth_axis = port["camera"][:3, 2]
    center_uv = np.array([773.0, _seam_y(773.0)])
    center_id = int(np.argmin(np.sum((uv - center_uv) ** 2, axis=1)))
    oral, oral_f, oral_rgb = _oral_mesh(amount, pose[center_id], rel, depth_axis)
    return {"v": out_v, "f": np.asarray(out_f, np.int32),
            "ids": np.asarray(out_ids, np.int32), "weights": np.asarray(out_weights, np.float32),
            "oral": oral, "oral_f": oral_f, "oral_rgb": oral_rgb}


def texture():
    from estuary.material import closed_atlas
    from opal.skin import skin_render as s

    return closed_atlas(s.portrait_texture()).astype(np.float32, copy=False)
