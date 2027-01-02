"""Render keyed native oral studies in the registered clothed portrait scene."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
PORT = ROOT / "port"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PORT))

from keelmove import oral
from opal.skin import skin_render as s


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray


def recompute_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted vertex normals from the supplied current surface."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("vertices and faces must have shapes (n, 3) and (m, 3)")
    tri = v[f]
    face_normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal = np.zeros_like(v)
    for corner in range(3):
        np.add.at(normal, f[:, corner], face_normal)
    length = np.linalg.norm(normal, axis=1)
    valid = length > 1e-12
    normal[valid] /= length[valid, None]
    return normal.astype(np.float32)


def keyed_mesh(study, frame: int, faces: np.ndarray | None = None) -> Mesh:
    """Select a keyed study surface without altering any saved vertex."""
    if frame < 0 or frame >= len(study["v"]):
        raise IndexError(f"frame {frame} outside study")
    if faces is None:
        faces = s.model()["f"]
    topology = np.asarray(faces)
    vertices = np.asarray(study["v"][frame]).copy()
    return Mesh(vertices, topology.copy(), recompute_normals(vertices, topology))


def yaw_mesh(vertices, faces, joints, names, degrees: float) -> Mesh:
    """Yaw around c_head's joint pivot, carrying only the supplied head surface."""
    vertices = np.asarray(vertices)
    names = np.asarray(names).astype(str)
    if "c_head" not in names:
        raise ValueError("joint names do not include c_head")
    pivot = np.asarray(joints)[int(np.flatnonzero(names == "c_head")[0]), :3]
    rotation = Rotation.from_euler("y", float(degrees), degrees=True).as_matrix()
    posed = (vertices - pivot) @ rotation.T + pivot
    topology = np.asarray(faces)
    return Mesh(posed, topology.copy(), recompute_normals(posed, topology))


@lru_cache(maxsize=1)
def _renderer():
    from opal.ensemble import cape, view
    from opal.recovery import face_coordinates
    from opal.sweep.tips import refine
    from keelmove.groom import refine as refine_groom
    from keelmove.regalia import fitted as fitted_regalia

    cape.setup()
    refined_hair = refine_groom(refine(cape.groom()))
    view.groom = lambda: refined_hair
    atlas = oral.texture()
    s.still.portrait_texture = lambda: atlas
    original = s.model()
    with np.load(fitted_regalia.ARTIFACT, allow_pickle=False) as source:
        garment_source = {name: source[name].copy() for name in ("v", "f", "mat")}
    static_v, static_f, static_lab, static_attr = s.still.prepare(
        original, [(garment_source["v"], garment_source["f"])], True)
    nbody = len(original["v"])
    nfaces = len(original["f"])
    if not np.array_equal(static_v[:nbody], original["v"]):
        raise ValueError("registered garment body vertices no longer match the native body")
    garment_faces = static_f[nfaces:].astype(np.int64) - nbody
    garment_vertices = static_v[nbody:].copy()
    garment_labels = static_lab[nfaces:].copy()
    garment_labels[:] = garment_source["mat"]
    garment_attr = static_attr[nbody:].copy()
    return dict(atlas=atlas, view=view, cape=cape, face_coordinates=face_coordinates,
                body=original, garment_v=garment_vertices,
                garment_f=garment_faces, garment_lab=garment_labels,
                garment_attr=garment_attr, static_attr=static_attr[:nbody].copy(),
                static_lab=static_lab[:nfaces].copy())


def _scene(key: str, frame: int):
    r = _renderer()
    mesh = oral.geometry(key, frame)
    nbody = len(r["body"]["v"])
    expected_body = oral.corrected_body(key, frame)
    if len(mesh["v"]) < nbody or not np.allclose(mesh["v"][:nbody], expected_body, atol=5e-5, rtol=0):
        raise ValueError("oral geometry must preserve the corrected keyed body as its vertex prefix")
    uv, _ = s.still.face_map()
    exterior = ((uv[:, 0] < 610) | (uv[:, 0] > 935) |
                (uv[:, 1] < 655) | (uv[:, 1] > 865))
    if not np.array_equal(mesh["v"][:nbody][exterior], oral._study(key)["v"][frame][exterior]):
        raise ValueError("neutral mouth correction changed body vertices outside the registered lip region")
    vertices = np.vstack([mesh["v"], r["garment_v"]]).astype(np.float32)
    garment_faces = r["garment_f"] + len(mesh["v"])
    faces = np.vstack([mesh["f"], garment_faces]).astype(np.int32)
    labels = np.r_[mesh["part"], r["garment_lab"]]
    rgb = np.vstack([mesh["rgb"], np.zeros((len(garment_faces), 3), dtype=np.uint8)])
    attrs = np.zeros((len(vertices), 12), dtype=np.float32)
    attrs[:nbody] = r["static_attr"]
    attrs[nbody:len(mesh["v"]), 6:9] = vertices[nbody:len(mesh["v"])]
    garment_start = len(mesh["v"])
    attrs[garment_start:] = r["garment_attr"]
    attrs[:nbody, 6:9] = r["face_coordinates"](r["body"])
    study_index = int(oral._study(key)["indices"][frame])
    absolute, _, origin = oral.head_transform(study_index)
    attrs[nbody:len(mesh["v"]), 9:12] = absolute.inv().apply(vertices[nbody:len(mesh["v"])] - origin)
    attrs[:, :3] = recompute_normals(vertices, faces)
    return vertices, faces, labels, rgb, attrs, len(mesh["f"])


def _shade_pixels(values, labels, rgb, face_ids, view, oral_face_count, yaw, gap=0.):
    from opal.ensemble import view as ensemble_view

    colors = np.empty((len(values), 3), dtype=np.float32)
    body = labels == 0
    if body.any():
        studio_values = values[body].copy()
        studio_values[:, 6] = 1000.
        color = s.still.shade(studio_values, labels[body], view)
        color = s.daylight.apply(values[body, 6:9], s.unit(values[body, :3]), yaw,
                                 values[body, 11], color, s.daylight.Light(.7, .49, .35))
        color = portrait_relief(values[body, 6:9], values[body, :3], color, yaw)
        colors[body] = color
    fabric = (face_ids >= oral_face_count) & ~body
    if fabric.any():
        colors[fabric] = ensemble_view.fabric(s.unit(values[fabric, :3]), labels[fabric],
                                              view, values[fabric, 3])
    oral_faces = ~fabric & ~body
    if oral_faces.any():
        material = rgb[face_ids[oral_faces]].astype(np.float32)
        parts = labels[oral_faces]
        normal = s.unit(values[oral_faces, :3])
        key = s.unit(np.array([-.63, .75, .38]))
        diffuse = .48 + .52 * np.maximum(normal @ key, 0.)
        half = s.unit(key + s.unit(view))
        specular = np.maximum(normal @ half, 0.) ** 28
        local = values[oral_faces, 9:12]
        bind = oral._body()['studio_rest_head_state']
        position = Rotation.from_quat(bind[3:7]).apply(local) + bind[:3]*10.
        dental_rotation, dental_translation = oral.dental_registration()
        contact_points = dental_rotation.inv().apply(position - dental_translation)
        contact = contact_occlusion(contact_points, gap)
        cavity = parts == 1
        gum = np.isin(parts, (2, 4, 7))
        tongue = parts == 6
        teeth = np.isin(parts, (3, 5))
        coverage = 1. - np.exp(-float(gap) / 1.5)
        material[cavity] = [46., 17., 23.]
        material[gum] = [151., 75., 80.]
        material[tongue] = [101., 41., 48.]
        material[teeth] = [239., 226., 204.]
        diffuse[cavity] *= .58
        diffuse[gum | tongue] *= 1. - .24 * contact[gum | tongue]
        # Soft frontal fill, directional highlights, and a deeper lower arch.
        enamel = np.abs(normal[teeth] @ view)
        diffuse[teeth] = .45 + .29 * enamel + .12 * np.abs(normal[teeth] @ key)
        diffuse[parts == 5] *= .82
        diffuse[tongue] *= .82
        transmission = 1. - contact * np.where(cavity, .45, .88)
        colors[oral_faces] = (material * diffuse[:, None] +
                              (teeth * specular * coverage)[:, None] * [14., 12., 9.]) * transmission[:, None]
    return colors


def _smoothstep(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


@lru_cache(maxsize=1)
def _registered_head_y_extent() -> tuple[float, float]:
    renderer = _renderer()
    head_ids = s.still.head()["ids"]
    coordinates = renderer["face_coordinates"](renderer["body"])
    head_y = coordinates[head_ids, 1]
    return float(head_y.min()), float(head_y.max())


def portrait_relief(points: np.ndarray, normals: np.ndarray, rgb: np.ndarray,
                    yaw: float) -> np.ndarray:
    """Add restrained, normal-driven key and return light to registered skin."""
    points = np.asarray(points, dtype=np.float32)
    normals = np.asarray(normals, dtype=np.float32)
    normal = s.unit(normals)
    base = np.asarray(rgb, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or normal.shape != points.shape:
        raise ValueError("points and normals must have shape (n, 3)")
    if base.shape != (len(points), 3):
        raise ValueError("rgb must have shape (n, 3)")
    if not np.isfinite(yaw):
        raise ValueError("yaw must be finite")

    x, y, z = points.T
    across = np.abs(x)
    front = _smoothstep((z - 66.) / 28.)
    width = _smoothstep((78. - across) / 12.)
    visible = _smoothstep((70. - abs(float(yaw))) / 50.)
    head_min, head_max = _registered_head_y_extent()
    head = (_smoothstep((y - (head_min - 38.)) / 38.) *
            _smoothstep((head_max + 20. - y) / 20.))
    normal_valid = np.linalg.norm(normals, axis=1) > 1e-8
    face = front * width * visible * head * normal_valid
    key_dir = s.unit(np.array([-.48, .24, .84], dtype=np.float32))
    key = np.maximum(normal @ key_dir, 0.)
    warm_key = face * (key - .34)

    jaw = face * _smoothstep((1552. - y) / 22.) * _smoothstep((y - 1370.) / 30.)
    return_dir = s.unit(np.array([.42, .08, .90], dtype=np.float32))
    return_light = np.maximum(normal @ return_dir, 0.)
    cool_return = jaw * (.28 + .72 * return_light)

    orbit = (_smoothstep((across - 12.) / 10.) * _smoothstep((55. - across) / 12.) *
             _smoothstep((y - 1604.) / 7.) * _smoothstep((1630. - y) / 8.))
    eye_fill = face * orbit * (.35 + .65 * np.maximum(normal[:, 2], 0.))

    out = base.copy()
    out += warm_key[:, None] * np.array([17., 8., 2.], dtype=np.float32)
    out += cool_return[:, None] * np.array([-.5, 3.2, 10.], dtype=np.float32)
    out += eye_fill[:, None] * np.array([3.2, 3.5, 3.8], dtype=np.float32)
    return out


def _draw_panel(image, body_z, camera, panel):
    """Rasterize the inset over the room using its own fitted surface and depth."""
    faces = np.asarray(panel["f"], dtype=np.int32)
    projected = np.asarray(panel["v"]) @ camera[:3] + camera[3]
    panel_z, tri, bary = s.raster(projected, faces, image.shape[1], image.shape[0])
    visible = (tri >= 0) & (~np.isfinite(body_z) | (panel_z > body_z))
    if not visible.any():
        return
    normals = s.normals(panel["v"], faces)
    view_dir = camera[:3, 2]
    normals[normals @ view_dir < 0] *= -1
    key = s.unit(np.array([-.58, .76, .55]))
    diffuse = np.maximum(normals @ key, 0.)
    half = s.unit(view_dir + key)
    specular = np.maximum(normals @ half, 0.)
    metal = panel["metal"][:, None]
    colors = np.clip(panel["rgb"].astype(np.float32) * (.46 + .60 * diffuse[:, None]) +
                     metal * specular[:, None] ** 28 * [244, 215, 179], 0, 255)
    ids = tri[visible]
    image[visible] = np.clip(np.einsum("ij,ijk->ik", bary[visible], colors[faces[ids]]), 0, 255)


def contact_occlusion(points: np.ndarray, gap: float) -> np.ndarray:
    """Smooth 3D inter-lip shadow from head-space distance and recess depth."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("contact points must have shape (n, 3)")
    if not np.isfinite(gap) or gap < 0.:
        raise ValueError("mouth gap must be finite and non-negative")
    # Light enters through the lips. Distance behind the incisors and
    # approach to either commissure reduce the solid angle of that opening.
    x, y, z = points.T
    side = np.exp(-np.square(x / 19.))
    recess = np.exp(-np.abs(z) / 19.)
    edge = .72 + .28 * np.exp(-np.square((y + .9) / 2.8))
    return 1. - (1. - np.exp(-gap / 1.9)) * side * recess * edge


def _render_image(key: str, frame: int, yaw: float, wide: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from opal import recovery
    from opal.platform import room

    vertices, faces, labels, rgb, attrs, oral_face_count = _scene(key, frame)
    gap = oral.landmark_gap(key, frame)
    atlas = oral.opening_texture(_renderer()['atlas'], gap)
    from keelmove import fixation
    current_index = int(oral._study(key)["indices"][frame])
    centers, head_rotation, origin = fixation.native_eye_pose(oral, current_index)
    neutral_index = int(oral._study(key)["indices"][0])
    neutral_centers, neutral_head, neutral_origin = fixation.native_eye_pose(oral, neutral_index)
    neutral_target = neutral_origin + neutral_head @ neutral_centers.mean(axis=0) + np.array([0., 0., 1200.])
    neutral_gaze = fixation.eye_rotations(neutral_centers, neutral_head, neutral_target, head_origin=neutral_origin)
    current_gaze = fixation.eye_rotations(centers, head_rotation, neutral_target, head_origin=origin)
    study = oral._study(key)
    weights = study["weights"][frame]
    weight_names = np.asarray(study["names"]).astype(str).tolist()
    blink = np.array([weights[weight_names.index("eyesClosed_R")], weights[weight_names.index("eyesClosed_L")]])
    atlas = fixation.rotate_registered_iris(atlas, neutral_gaze, current_gaze, blink)
    s.still.portrait_texture = lambda: atlas
    if wide:
        cam = _renderer()["view"].camera(float(yaw))
        width, height = 1944, 856
    else:
        cam = recovery.camera(float(yaw))
        width = height = 1200
    projected = vertices @ cam[:3] + cam[3]
    depth, tri, bary = s.raster(projected, faces, width, height)
    yy, xx = np.mgrid[:height, :width]
    image = s.still.backdrop(xx / width, yy / height).astype(np.float32)
    for top in range(0, height, 48):
        rows = slice(top, min(top + 48, height))
        active = tri[rows] >= 0
        if not active.any():
            continue
        face_ids = tri[rows][active]
        values = np.einsum("ij,ijk->ik", bary[rows][active], attrs[faces[face_ids]])
        face_labels = labels[face_ids]
        image[rows][active] = _shade_pixels(values, face_labels, rgb, face_ids,
                                                cam[:3, 2], oral_face_count, yaw, gap)
    from keelmove.lip_samples import refine
    refine(image, projected, faces, attrs, labels, rgb, cam[:3, 2], oral_face_count,
           yaw, gap, _shade_pixels, s.raster, wide)
    if wide:
        room_plate = room._plate()[1]
        background = ~np.isfinite(depth)
        image[background] = room_plate[background]
        from keelmove.inset import fitted
        _draw_panel(image, depth, cam, fitted.build())
        room._contact_shadow(image, depth)
    else:
        image = cv.resize(image, (1200, 1200), interpolation=cv.INTER_AREA)
    absolute, relative, origin = oral.head_transform(int(oral._study(key)["indices"][frame]))
    from opal.fall import drape
    _renderer()["view"].paint_hair(image, depth, cam, relative.as_matrix(), origin - drape._HEAD)
    if wide:
        image = room.to_uint8(image)
    else:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image, depth, cam


def render(key: str, frame: int, yaw: float = 0., wide: bool = False) -> np.ndarray:
    """Render one timed oral study frame as RGB uint8 portrait or wide composition."""
    if key not in ("003", "040"):
        raise ValueError("key must be '003' or '040'")
    if not np.isfinite(yaw) or not -89. <= float(yaw) <= 89.:
        raise ValueError("yaw must be finite and within the visible front hemisphere")
    image, _, _ = _render_image(key, frame, float(yaw), bool(wide))
    return image


def render_studies(output: Path | None = None) -> list[Path]:
    """Write the requested labeled expression and composition review evidence."""
    from PIL import Image, ImageDraw

    output = output or ROOT / "keelmove/expression-study/integrated"
    output.mkdir(parents=True, exist_ok=True)
    saved = []
    selections = (("003", (0, 10, 14, 16)), ("040", (3, 29, 51, 113)))
    panels = []
    for key, frames in selections:
        for frame in frames:
            image = render(key, frame)
            panel = Image.fromarray(image).resize((300, 300), Image.Resampling.LANCZOS)
            labeled = Image.new("RGB", (300, 326), "#171620")
            labeled.paste(panel, (0, 26))
            ImageDraw.Draw(labeled).text((10, 7), f"{key}:{frame}", fill="white")
            panels.append(labeled)
    sheet = Image.new("RGB", (1200, 652), "#171620")
    for index, panel in enumerate(panels):
        sheet.paste(panel, ((index % 4) * 300, (index // 4) * 326))
    faces = output / "faces.jpg"
    sheet.save(faces, quality=96, subsampling=0)
    saved.append(faces)

    detail = Image.new("RGB", (1200, 652), "#171620")
    from opal import recovery
    for index, (key, frame) in enumerate((pair for key, frames in selections for pair in ((key, f) for f in frames))):
        image = Image.fromarray(render(key, frame))
        geometry = oral.geometry(key, frame)
        camera = recovery.camera(0.)
        mouth_x, mouth_y, _ = geometry["v"][2747] @ camera[:3] + camera[3]
        mx = int(round(mouth_x)); my = int(round(mouth_y))
        mouth = image.crop((mx - 140, my - 66, mx + 140, my + 66)).resize((300, 140), Image.Resampling.LANCZOS)
        lids = image.crop((mx - 145, my - 300, mx + 145, my - 170)).resize((300, 134), Image.Resampling.LANCZOS)
        x, y = (index % 4) * 300, (index // 4) * 326
        detail.paste(mouth, (x, y + 26))
        detail.paste(lids, (x, y + 166))
        ImageDraw.Draw(detail).text((x + 8, y + 7), f"{key}:{frame} mouth / lids", fill="white")
    detail_path = output / "detail.jpg"
    detail.save(detail_path, quality=96, subsampling=0)
    saved.append(detail_path)

    for name, key, frame, yaw in (("oblique.jpg", "040", 29, 35.),):
        image = Image.fromarray(render(key, frame, yaw=yaw)).resize((600, 600), Image.Resampling.LANCZOS)
        image2 = Image.fromarray(render("003", 14, yaw=yaw)).resize((600, 600), Image.Resampling.LANCZOS)
        pair = Image.new("RGB", (1200, 626), "#171620")
        pair.paste(image, (0, 26)); pair.paste(image2, (600, 26))
        draw = ImageDraw.Draw(pair); draw.text((8, 7), "040:29 35 degrees", fill="white")
        draw.text((608, 7), "003:14 35 degrees", fill="white")
        path = output / name; pair.save(path, quality=96, subsampling=0); saved.append(path)
    wide = render("040", 29, wide=True)
    wide_path = output / "wide.jpg"
    Image.fromarray(cv.resize(wide, (972, 428), interpolation=cv.INTER_AREA)).save(wide_path, quality=96, subsampling=0)
    saved.append(wide_path)
    return saved
