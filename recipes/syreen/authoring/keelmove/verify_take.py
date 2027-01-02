"""Verify the full timed oral take against supplied character and raster contracts."""
from __future__ import annotations

import json

import numpy as np
from scipy.spatial.transform import Rotation

from gauge.measure import IDS
from keelmove import oral
from keelmove import neutral
from opal.skin import skin_render as skin


def _face_vertices(mesh, parts):
    faces = mesh["f"][np.isin(mesh["part"], parts)]
    return np.unique(faces.ravel())


def _bind_relative(vertices, index):
    absolute, _, origin = oral.head_transform(index)
    bind = oral._body()["studio_rest_head_state"]
    transform = absolute * Rotation.from_quat(bind[3:7]).inv()
    return transform.inv().apply(vertices - origin) + bind[:3] * 10.0


def _raster_counts(mesh, yaw):
    camera = skin.still.camera(skin.model(), "portrait", yaw)[1]
    projected = mesh["v"] @ camera[:3] + camera[3]
    projected[:, :2] += np.array([210, 130]) - projected[2747, :2]
    _, triangles, _ = skin.raster(projected, mesh["f"], 420, 260)
    visible = mesh["part"][triangles[triangles >= 0]]
    return {str(part): int(np.count_nonzero(visible == part)) for part in range(2, 8)}


def verify():
    body = oral._body()
    source_faces = oral.body_faces()
    tracks = {key: oral._study(key) for key in ("003", "040")}
    total = sum(len(track["v"]) for track in tracks.values())
    uv, _ = skin.still.face_map()
    reference = oral._head_local("040", 0)[0]
    seam_shift = float(neutral.correction(reference, uv)[[3318, 3319], 1].mean())
    relaxed_rotation, relaxed_translation = oral.dental_registration(0.0)
    source_rotation, source_translation = oral.dental_registration(1.0)
    registration_ok = (
        np.allclose(relaxed_rotation.as_matrix(), np.eye(3), atol=1e-10, rtol=0)
        and np.allclose(relaxed_translation, [3.0, 1552.8 + seam_shift, 131.0],
                        atol=1e-10, rtol=0)
        and np.allclose(source_rotation.as_euler("xyz", degrees=True), [0.0, 0.0, 2.2],
                        atol=1e-10, rtol=0)
        and np.allclose(source_translation, [3.0, 1552.8, 131.0], atol=1e-10, rtol=0)
    )
    if total != 211:
        raise AssertionError(f"expected 211 timed frames, found {total}")

    hand_elbow_max = {name: 0.0 for name in ("l_hand", "r_hand", "l_elbow")}
    hand_elbow_start = {}
    arch_reference = {"upper": None, "lower": None}
    arch_rms_max = {"upper": 0.0, "lower": 0.0}
    lower_centers = []
    lower_angles = []
    finite_min = np.inf
    max_abs_vertex = 0.0
    topology_ok = True
    frames = 0
    raster_results = {}
    keyframes = {("003", 0), ("003", 16), ("040", 0), ("040", 51),
                 ("003", 14), ("040", 3)}

    for key, track in tracks.items():
        for frame in range(len(track["v"])):
            mesh = oral.geometry(key, frame)
            frames += 1
            vertices = mesh["v"].astype(np.float64)
            if not np.isfinite(vertices).all():
                finite_min = -np.inf
            else:
                finite_min = min(finite_min, float(vertices.min()))
                max_abs_vertex = max(max_abs_vertex, float(np.abs(vertices).max()))
            topology_ok &= (mesh["f"].ndim == 2 and mesh["f"].shape[1] == 3
                            and int(mesh["f"].min()) >= 0 and int(mesh["f"].max()) < len(vertices)
                            and np.array_equal(mesh["f"][mesh["part"] == 0],
                                               np.delete(source_faces, oral._bridge_faces(), axis=0)))
            for region in hand_elbow_max:
                points = vertices[IDS[region]]
                if region not in hand_elbow_start:
                    hand_elbow_start[region] = points.copy()
                displacement = np.linalg.norm(points - hand_elbow_start[region], axis=1)
                hand_elbow_max[region] = max(hand_elbow_max[region], float(displacement.max()))

            for name, parts in (("upper", (2, 3)), ("lower", (4, 5))):
                ids = _face_vertices(mesh, parts)
                local = _bind_relative(vertices[ids], int(track["indices"][frame]))
                centered = local - local.mean(axis=0)
                reference = arch_reference[name]
                if reference is None:
                    arch_reference[name] = (ids.copy(), centered.copy())
                else:
                    ref_ids, ref_centered = reference
                    if not np.array_equal(ids, ref_ids):
                        topology_ok = False
                    if centered.shape == ref_centered.shape:
                        u, _, vt = np.linalg.svd(centered.T @ ref_centered)
                        correction = np.eye(3)
                        correction[-1, -1] = np.linalg.det(u @ vt)
                        aligned = centered @ u @ correction @ vt
                        arch_rms_max[name] = max(arch_rms_max[name], float(np.sqrt(np.mean((aligned-ref_centered)**2))))
            lower_ids = _face_vertices(mesh, (4, 5))
            lower_local = _bind_relative(vertices[lower_ids], int(track["indices"][frame]))
            lower_centers.append(lower_local.mean(axis=0))
            lower_angles.append(float(mesh["aperture"]))
            if (key, frame) in keyframes:
                raster_results[f"{key}:{frame}"] = {
                    "front": _raster_counts(mesh, 0.0),
                    "yaw35": _raster_counts(mesh, 35.0),
                }

    lower_centers = np.asarray(lower_centers)
    lower_travel = float(np.linalg.norm(lower_centers - lower_centers[0], axis=1).max())
    report = {
        "frames": frames,
        "neutral_dental_registration_matches_seam_and_source": bool(registration_ok),
        "finite_vertices": bool(np.isfinite(finite_min) and np.isfinite(max_abs_vertex)),
        "vertex_min": finite_min,
        "max_abs_vertex": max_abs_vertex,
        "facial_topology_stable": bool(topology_ok),
        "bind_relative_arch_rms_max_mm": arch_rms_max,
        "lower_hinge_travel_mm": lower_travel,
        "aperture_min_max": [float(min(lower_angles)), float(max(lower_angles))],
        "stationary_support_max_displacement_mm": hand_elbow_max,
        "raster_visible_pixels_by_part": raster_results,
    }
    failures = []
    if frames != 211: failures.append("frame count")
    if not registration_ok: failures.append("neutral dental registration or smirk endpoint")
    if not report["finite_vertices"]: failures.append("non-finite vertices")
    if not topology_ok: failures.append("facial/dental topology changed")
    if max(arch_rms_max.values()) > 0.05: failures.append("bind-relative dental arch drift exceeds 0.05 mm")
    if lower_travel < 1.0: failures.append("lower hinge travel below 1 mm")
    if max(hand_elbow_max["l_hand"], hand_elbow_max["r_hand"]) > 0.1:
        failures.append("original hand moved more than 0.1 mm")
    if hand_elbow_max["l_elbow"] > 0.1: failures.append("left elbow support moved more than 0.1 mm")
    for label, expected in (("003:0", False), ("003:16", False), ("040:0", False),
                            ("040:51", False), ("003:14", True), ("040:3", True)):
        if label not in raster_results:
            failures.append(f"missing raster sample {label}")
            continue
        for view in ("front", "yaw35"):
            count = sum(raster_results[label][view].values())
            if (count > 0) != expected:
                failures.append(f"{label} {view} expected teeth visibility {expected}, got {count} pixels")
    report["failed_checks"] = failures
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    verify()
