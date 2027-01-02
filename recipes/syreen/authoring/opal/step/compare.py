from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

Q = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def camera_projection(vertices: np.ndarray, camera: np.ndarray) -> np.ndarray:
    return np.asarray(vertices) @ np.asarray(camera)[:3] + np.asarray(camera)[3]


def load_models():
    with np.load(Q / "daybreakfit/curve/day-bed.npz") as archive:
        baseline = archive["v"].astype(np.float64)
        faces = archive["f"].astype(np.int32)
    models = {"Daybreakfit": baseline}
    for label, path in (("bendline/best", Q / "bendline/best.npz"),
                        ("bendrest/delta", Q / "bendrest/delta.npz")):
        with np.load(path) as archive:
            models[label] = baseline + archive["delta"].astype(np.float64)
    return models, faces, baseline


def _parts():
    sys.path.insert(0, str(Q / "bendline"))
    from evaluator import PoseEvaluator
    return PoseEvaluator.load().runtime


def _contact_bounds(models, runtime):
    faces = runtime.F
    selectors = {name: runtime.vt == name for name in ("r_foot", "l_foot", "l_shin")}
    ids = np.flatnonzero(np.logical_or.reduce(list(selectors.values())))
    samples = np.concatenate([v[ids] for v in models.values()])
    pad = np.array([62., 44., 48.])
    lo, hi = samples.min(axis=0) - pad, samples.max(axis=0) + pad
    return selectors, faces, lo, hi


def _safe_closest_triangle(point, triangle):
    from bendrest.solve import closest_triangle

    p = np.asarray(point, dtype=np.float64)
    tri = np.asarray(triangle, dtype=np.float64)
    area2 = float(np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])))
    scale = max(float(np.linalg.norm(tri[1] - tri[0])),
                float(np.linalg.norm(tri[2] - tri[0])), float(np.linalg.norm(tri[2] - tri[1])), 1.)
    if area2 > 1e-12 * scale * scale:
        return closest_triangle(p, tri)
    best_point, best_distance = tri[0], float(np.linalg.norm(p - tri[0]))
    for start, end in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
        edge = end - start
        denom = float(np.dot(edge, edge))
        t = float(np.clip(np.dot(p - start, edge) / denom, 0., 1.)) if denom else 0.
        candidate = start + t * edge
        distance = float(np.linalg.norm(p - candidate))
        if distance < best_distance:
            best_point, best_distance = candidate, distance
    return best_point, best_distance


def _safe_surface_distances(points, opposing, faces):
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(opposing, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles - centers[:, None], axis=2).max(axis=1)
    tree = cKDTree(centers)
    distances = np.full(len(points), np.inf)
    closest = np.zeros((len(points), 3))
    for i, point in enumerate(points):
        center_distance, nearest = tree.query(point)
        candidates = tree.query_ball_point(point, float(center_distance + radii[nearest] + radii.max()))
        for face_index in candidates:
            candidate, distance = _safe_closest_triangle(point, triangles[face_index])
            if distance < distances[i]:
                distances[i], closest[i] = distance, candidate
    return distances, closest


def measure_patch_safe(source, opposing, source_faces, opposing_faces, threshold_mm=3.):
    source = np.asarray(source, dtype=np.float64)
    opposing = np.asarray(opposing, dtype=np.float64)
    source_dist, _ = _safe_surface_distances(source, opposing, opposing_faces)
    opposing_dist, _ = _safe_surface_distances(opposing, source, source_faces)
    source_near, opposing_near = source[source_dist <= threshold_mm], opposing[opposing_dist <= threshold_mm]
    source_center = source_near.mean(axis=0) if len(source_near) else np.zeros(3)
    opposing_center = opposing_near.mean(axis=0) if len(opposing_near) else np.zeros(3)
    direction = opposing_center - source_center
    length = np.linalg.norm(direction)
    if length:
        direction /= length
    return {"threshold_mm": float(threshold_mm),
            "source_vertices_within_threshold": int(len(source_near)),
            "opposing_vertices_within_threshold": int(len(opposing_near)),
            "source_spread_mm_xyz": np.ptp(source_near, axis=0).tolist() if len(source_near) else [0., 0., 0.],
            "opposing_spread_mm_xyz": np.ptp(opposing_near, axis=0).tolist() if len(opposing_near) else [0., 0., 0.],
            "opposing_direction_xyz": direction.tolist(),
            "source_distance_min_mm": float(source_dist.min(initial=np.inf)),
            "opposing_distance_min_mm": float(opposing_dist.min(initial=np.inf))}



def _raster_view(vertices, faces, width, height, bounds, camera, garment_faces=None):
    import importlib
    port_path = Q / "port"
    sys.path.insert(0, str(port_path))
    if "fit" in sys.modules and Path(sys.modules["fit"].__file__).resolve() != port_path / "fit.py":
        del sys.modules["fit"]
    from opal.skin import skin_render as s
    importlib.import_module("fit")

    projected = camera_projection(vertices, camera)
    camera = np.asarray(camera).copy()
    camera[3, 2] += 1.0 - float(projected[:, 2].min())
    x0, x1, y0, y1 = bounds
    screen = np.empty_like(projected)
    screen[:, 0] = (projected[:, 0] - x0) * width / (x1 - x0)
    screen[:, 1] = (y1 - projected[:, 1]) * height / (y1 - y0)
    depth, index, bary = s.raster(screen, faces, width, height)
    valid = index >= 0
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = (28, 30, 33)
    normals = s.normals(vertices, faces)
    tri = faces[index[valid]]
    interpolated = s.unit(np.einsum("ij,ijk->ik", bary[valid], normals[tri]))
    light = s.unit(np.array([-.38, .72, .58]))
    diffuse = np.maximum(interpolated @ light, 0.)
    fill = np.maximum(interpolated @ s.unit(np.array([.45, .12, .89])), 0.)
    shade = (45. + 154. * diffuse + 35. * fill).clip(36, 226)
    colors = shade[:, None] * np.array([1.0, .985, .95])
    if garment_faces is not None:
        garment = garment_faces[index[valid]]
        colors[garment] = np.array([105., 42., 77.]) * (.46 + .54 * diffuse[garment, None])
    image[valid] = np.rint(colors.clip(0, 255)).astype(np.uint8)
    return Image.fromarray(image)


def _panel(image, label, target_size):
    image = image.resize(target_size, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, target_size[0], 29), fill=(10, 12, 15))
    draw.text((10, 7), label, fill=(248, 246, 240))
    return image


def _contact_sheet(models, faces, runtime):
    selectors, _, _, _ = _contact_bounds(models, runtime)
    focus_ids = np.flatnonzero(np.logical_or.reduce(list(selectors.values())))
    views = [
        ("FRONT · contact", np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., 1.]])),
        ("OBLIQUE · contact", np.array([[.866, 0., -.5], [.25, -.866, .433], [.433, .5, .75]])),
        ("OVERHEAD · contact", np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])),
    ]
    scale = 2
    cell = (620, 390)
    sheet = Image.new("RGB", (cell[0] * len(views), cell[1] * len(models)), (21, 23, 26))
    for row, (label, vertices) in enumerate(models.items()):
        for col, (title, matrix) in enumerate(views):
            cam = np.vstack((matrix, np.zeros(3)))
            focus = np.concatenate([v[focus_ids] for v in models.values()])
            projected_focus = camera_projection(focus, cam)
            pad_x, pad_y = 42., 35.
            bounds = (float(projected_focus[:, 0].min() - pad_x),
                      float(projected_focus[:, 0].max() + pad_x),
                      float(projected_focus[:, 1].min() - pad_y),
                      float(projected_focus[:, 1].max() + pad_y))
            rendered = _raster_view(vertices, faces, cell[0] * scale, cell[1] * scale,
                                    bounds, cam)
            panel = _panel(rendered, f"{label}  |  {title}", cell)
            sheet.paste(panel, (col * cell[0], row * cell[1]))
    sheet.save(OUT / "comparison.jpg", quality=96, subsampling=0, optimize=True)


def _silhouette_sheet(models, faces, runtime):
    camera = np.vstack((np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., 1.]]), np.zeros(3)))
    all_vertices = np.concatenate(list(models.values()))
    bounds = (float(all_vertices[:, 0].min() - 60), float(all_vertices[:, 0].max() + 60),
              float(-all_vertices[:, 1].max() - 45), float(-all_vertices[:, 1].min() + 45))
    base = models["Daybreakfit"]
    centers = base[faces].mean(axis=1)
    labels = np.asarray(runtime.ft)
    # Simplified plum cloth covers the torso and proximal thigh sections only.
    garment = labels == "torso"
    for name in ("l_thigh", "r_thigh"):
        thigh = labels == name
        if np.any(thigh):
            hip_edge = np.percentile(centers[thigh, 2], 72.)
            garment |= thigh & (centers[:, 2] >= hip_edge)
    cell = (820, 510)
    sheet = Image.new("RGB", (cell[0], cell[1] * len(models)), (21, 23, 26))
    floor_screen_y = (-float(base[:, 1].min()) - bounds[2]) / (bounds[3] - bounds[2]) * cell[1]
    for row, (label, vertices) in enumerate(models.items()):
        rendered = _raster_view(vertices, faces, cell[0] * 2, cell[1] * 2,
                                bounds, camera, garment_faces=garment)
        panel = _panel(rendered, f"{label}  |  fixed front camera and bed support · plum hip/torso, exposed legs", cell)
        draw = ImageDraw.Draw(panel)
        y = round(floor_screen_y)
        draw.line((12, y, cell[0] - 12, y), fill=(100, 118, 131), width=2)
        sheet.paste(panel, (0, row * cell[1]))
    sheet.save(OUT / "silhouettes.jpg", quality=96, subsampling=0, optimize=True)


def clearance_report(models, runtime):
    sys.path.insert(0, str(Q))
    faces = np.asarray(runtime.F, dtype=np.int64)
    vt, ft = np.asarray(runtime.vt), np.asarray(runtime.ft)
    report = {"threshold_mm": 3.0, "measurement": "two-way vertex-to-opposing-triangle Euclidean surface distance",
              "poses": {}}
    for label, vertices in models.items():
        entry = {}
        for source_name, target_name, key in (("r_foot", "l_shin", "right_foot_to_left_shin"),
                                               ("r_foot", "l_foot", "right_foot_to_left_foot")):
            source_mask, target_mask = vt == source_name, vt == target_name
            source_faces = faces[ft == source_name]
            target_faces = faces[ft == target_name]
            remap_source = np.full(len(vt), -1, dtype=np.int64)
            remap_source[np.flatnonzero(source_mask)] = np.arange(source_mask.sum())
            remap_target = np.full(len(vt), -1, dtype=np.int64)
            remap_target[np.flatnonzero(target_mask)] = np.arange(target_mask.sum())
            entry[key] = measure_patch_safe(vertices[source_mask], vertices[target_mask],
                                            remap_source[source_faces], remap_target[target_faces], 3.0)
        report["poses"][label] = entry
    return report


def main():
    models, faces, _ = load_models()
    runtime = _parts()
    _contact_sheet(models, faces, runtime)
    _silhouette_sheet(models, faces, runtime)
    report = clearance_report(models, runtime)
    (OUT / "clearance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
