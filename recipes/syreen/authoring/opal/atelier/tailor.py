"""Separate, surface-fitted plum and gold costume layers in world millimetres."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
POSE = ROOT / "daybreakfit/curve/day-bed.npz"


def _unit(values):
    length = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(length, 1.e-10)


def _triangles(vertices, faces):
    triangles = vertices[faces]
    normals = _unit(np.cross(triangles[:, 1] - triangles[:, 0],
                             triangles[:, 2] - triangles[:, 0]))
    return triangles.mean(axis=1), normals


def _surface_at(points, body, faces, face_centers, face_normals, toward):
    """Interpolate the closest visible native triangle in the longitudinal/height plane."""
    tree = cKDTree(face_centers[:, (0, 2)])
    _, nearest = tree.query(np.asarray(points)[:, (0, 2)], k=12)
    result, normals = [], []
    for target, choices in zip(points, np.atleast_2d(nearest)):
        candidates = choices[face_normals[choices] @ toward > -0.05]
        if not len(candidates):
            candidates = choices
        tri_ids = faces[candidates]
        tri = body[tri_ids]
        # Match the requested longitudinal/height position, then choose the camera side.
        center = tri.mean(axis=1)
        score = np.sum((center[:, (0, 2)] - target[[0, 2]]) ** 2, axis=1)
        score += np.maximum(0., -(face_normals[candidates] @ toward)) ** 2 * 10000.
        local = int(np.argmin(score))
        picked = tri[local]
        normal = face_normals[candidates[local]]
        # Interpolate on the selected native triangle instead of snapping the trim
        # to face centres, which creates visible stair-steps on a dense curved body.
        projected = picked[:, (0, 2)]
        a, b, c = projected
        q = target[[0, 2]]
        e0, e1, d = b - a, c - a, q - a
        det = e0[0] * e1[1] - e0[1] * e1[0]
        if abs(det) > 1.e-8:
            wb = (d[0] * e1[1] - d[1] * e1[0]) / det
            wc = (e0[0] * d[1] - e0[1] * d[0]) / det
            weights = np.maximum([1. - wb - wc, wb, wc], 0.)
            weights /= max(weights.sum(), 1.e-9)
            point = weights @ picked
        else:
            point = picked.mean(axis=0)
        result.append(point + normal * 3.0)
        normals.append(normal)
    return np.asarray(result), np.asarray(normals)


def _patch(body, body_faces, centers, normals, toward, x_range, z_range, material):
    center = body[body_faces].mean(axis=1)
    choose = ((center[:, 0] >= x_range[0]) & (center[:, 0] <= x_range[1])
              & (center[:, 2] >= z_range[0]) & (center[:, 2] <= z_range[1])
              & (normals @ toward > 0.02))
    source_faces = body_faces[choose]
    source_normals = normals[choose]
    if not len(source_faces):
        raise ValueError(f"empty fitted costume panel: x={x_range}, z={z_range}")
    front = body[source_faces] + source_normals[:, None, :] * 3.0
    n = len(front)
    # Duplicate the fitted face at a controlled shell depth, close every cut edge.
    vertices = np.concatenate([front.reshape(-1, 3),
                               (front - source_normals[:, None, :] * 2.4).reshape(-1, 3)])
    front_faces = np.arange(n * 3).reshape(n, 3)
    back_faces = front_faces[:, ::-1] + n * 3
    faces = [front_faces, back_faces]
    edge_count = {}
    for tri in front_faces:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge_count[tuple(sorted((int(a), int(b))))] = (int(a), int(b))
    # Only boundary edges are walls; shared interior edges occur twice.
    counts = {}
    for tri in front_faces:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = tuple(sorted((int(a), int(b))))
            counts[key] = counts.get(key, 0) + 1
    walls = []
    for key, count in counts.items():
        if count == 1:
            a, b = edge_count[key]
            walls.extend(([a, b, b + n * 3], [a, b + n * 3, a + n * 3]))
    if walls:
        faces.append(np.asarray(walls, dtype=np.int32))
    faces = np.concatenate(faces).astype(np.int32)
    return vertices.astype(np.float32), faces, np.full(len(faces), material, np.uint8)


def _ribbon(points, width, material, normals=None):
    points = np.asarray(points, dtype=float)
    if normals is None:
        tangent = np.gradient(points, axis=0)
        side = _unit(np.cross(tangent, np.array([0., 0., 1.])))
        side[np.linalg.norm(side, axis=1) < .1] = [0., 1., 0.]
    else:
        tangent = np.gradient(points, axis=0)
        side = _unit(np.cross(normals, tangent))
    upper = points + side * width / 2
    lower = points - side * width / 2
    vertices = np.stack([upper, lower], axis=1).reshape(-1, 3)
    i = np.arange(len(points) - 1, dtype=np.int32) * 2
    faces = np.vstack([np.c_[i, i + 1, i + 2], np.c_[i + 1, i + 3, i + 2]])
    return vertices.astype(np.float32), faces, np.full(len(faces), material, np.uint8)


def _merge(groups):
    vertices, faces, materials = [], [], []
    offsets = {}
    offset = 0
    for name, (v, f, m) in groups.items():
        offsets[name] = (v.copy(), f.copy())
        vertices.append(v)
        faces.append(f + offset)
        materials.append(m)
        offset += len(v)
    return (np.concatenate(vertices), np.concatenate(faces), np.concatenate(materials), offsets)


@lru_cache(maxsize=1)
def build():
    """Build editable fitted layers; material IDs are 1 plum, 2 polished gold,
    3 aged gold, and 4 jewel. ``groups`` stores independently editable meshes.
    """
    with np.load(POSE) as archive:
        body, body_faces = archive["v"].astype(float), archive["f"].astype(np.int32)
    from opal.skin import skin_render as skin
    toward = skin.camera(0.)[:3, 2]
    centers, normals = _triangles(body, body_faces)
    groups = {
        "hip": _patch(body, body_faces, centers, normals, toward, (-520., -95.),
                      (55., 310.), 1),
        "bodice": _patch(body, body_faces, centers, normals, toward, (-65., 325.),
                         (185., 505.), 1),
    }
    # Raised gold piping follows the fitted panel's actual irregular outer silhouette.
    hip_edge = np.array([[-505, 0, 165], [-440, 0, 270], [-300, 0, 300],
                         [-150, 0, 270], [-105, 0, 155]], float)
    piping, pn = _surface_at(hip_edge, body, body_faces, centers, normals, toward)
    groups["hip_edge"] = _ribbon(piping, 5.0, 2, pn)

    # A broad fitted neckline and paired shoulder straps continue over the shoulders.
    neckline = np.array([[-38, 0, 380], [35, 0, 435], [130, 0, 463],
                         [220, 0, 455], [305, 0, 414]], float)
    neck, nn = _surface_at(neckline, body, body_faces, centers, normals, toward)
    groups["neck_edge"] = _ribbon(neck, 4.0, 2, nn)
    strap_groups = []
    for side in (-1., 1.):
        path = np.array([[side * 76, 0, 447], [side * 96, 0, 490],
                         [side * 112, 0, 535], [side * 115, 0, 565]], float)
        strap, sn = _surface_at(path, body, body_faces, centers, normals, toward)
        strap_groups.append(_ribbon(strap, 17.0, 1, sn))
    groups["straps"] = (np.concatenate([g[0] for g in strap_groups]),
                        np.concatenate([strap_groups[0][1], strap_groups[1][1] + len(strap_groups[0][0])]),
                        np.concatenate([g[2] for g in strap_groups]))

    # Continuous raised spiral appliqué, laid onto the same posed torso surface.
    t = np.linspace(0., 4.5 * np.pi, 280)
    radius = np.linspace(4., 61., len(t))
    spiral_targets = np.c_[125. + radius * np.cos(t), np.zeros_like(t),
                           335. + radius * np.sin(t)]
    spiral, sn = _surface_at(spiral_targets, body, body_faces, centers, normals, toward)
    groups["spiral"] = _ribbon(spiral, 7.0, 2, sn)

    # Bands are fitted directly over the visible native arm and wrist face sections.
    # Segment selection uses posed coordinates and the skin camera-facing shell.
    def cuffs(xlo, xhi, zlo, zhi):
        center = body[body_faces].mean(axis=1)
        chosen = ((center[:, 0] > xlo) & (center[:, 0] < xhi)
                  & (center[:, 2] > zlo) & (center[:, 2] < zhi)
                  & (normals @ toward > .08))
        tri = body_faces[chosen]
        if len(tri) == 0:
            return np.empty((0, 3), np.float32), np.empty((0, 3), np.int32), np.empty(0, np.uint8)
        surface = body[tri] + normals[chosen, None, :] * 3.2
        vv = surface.reshape(-1, 3)
        ff = np.arange(len(vv), dtype=np.int32).reshape(-1, 3)
        return vv.astype(np.float32), ff, np.full(len(ff), 3, np.uint8)

    arm_parts = [cuffs(350, 510, 240, 480), cuffs(-30, 130, 115, 245)]
    groups["arm_cuffs"] = (np.concatenate([g[0] for g in arm_parts]),
                           np.concatenate([arm_parts[0][1], arm_parts[1][1] + len(arm_parts[0][0])]),
                           np.concatenate([g[2] for g in arm_parts]))
    groups["wrist_cuffs"] = cuffs(510, 620, 220, 420)
    v, f, mat, exported_groups = _merge(groups)
    max_gap = float(np.max(np.abs(np.linalg.norm(
        v[:min(len(v), 1000)] - body[np.argmin(np.linalg.norm(
            body[None, :, :] - v[:min(len(v), 1000), None, :], axis=2), axis=1)], axis=1))))
    return {"v": v.astype(np.float32), "f": f.astype(np.int32), "mat": mat,
            "groups": exported_groups, "fit_max_gap_mm": max_gap,
            "shell_thickness_mm": 2.4, "body_vertex_count": len(body)}
