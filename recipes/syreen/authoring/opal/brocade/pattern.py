"""Rest-space clipped, thick brocade panels for the supplied Daybreakfit pose."""
from __future__ import annotations

from pathlib import Path

import numpy as np

Q = Path(__file__).resolve().parents[2]
BODY = Q / 'daybreakfit/curve/day-bed.npz'


def _normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    out = np.zeros_like(v, dtype=np.float64)
    for corner in range(3):
        np.add.at(out, f[:, corner], cross)
    length = np.linalg.norm(out, axis=1)
    return out / np.maximum(length[:, None], 1e-12)


def _clip(poly, distance, keep_positive):
    """Clip barycentric polygon against a signed rest-space scalar."""
    result = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        da, db = distance(a), distance(b)
        ina, inb = (da >= 0), (db >= 0)
        if not keep_positive:
            ina, inb = not ina, not inb
        if ina:
            result.append(a)
        if ina != inb:
            t = da / (da - db)
            result.append(a + t * (b - a))
    return result


def _field_clip(poly, field, positive=True):
    # field is evaluated in native REST millimetres at each barycentric point.
    return _clip(poly, field, positive)


def _build(a):
    rest = np.asarray(a['rest'], np.float64)
    posed = np.asarray(a['v'], np.float64)
    faces = np.asarray(a['f'], np.int64)
    names = [str(n) for n in a['names']]
    joints = dict(zip(names, np.asarray(a['rest_joints'], np.float64)))
    nrm = _normals(posed, faces)
    # Four barycentric subtriangles per original face; all output samples retain
    # their source face and exact barycentric map into the supplied posed mesh.
    grid = (np.eye(3), np.array([[.5, .5, 0], [0, .5, .5], [.5, 0, .5]]))
    local_tris = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]])
    base_bary = np.vstack(grid)
    base_bary = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                          [.5, .5, 0.], [0., .5, .5], [.5, 0., .5]])
    components = []

    def add_region(predicate, material, subdivided=False):
        def centerline(bary):
            return bary @ rest[ids]

        out_points, out_faces, out_mats = [], [], []
        point_ids = {}
        def vertex(bary):
            # Canonical rest position keys weld adjacent clipped source faces.
            r = bary @ rest[ids]
            key = tuple(np.round(r, 5))
            if key not in point_ids:
                point_ids[key] = len(out_points)
                p = bary @ posed[ids]
                normal = bary @ nrm[ids]
                normal /= max(np.linalg.norm(normal), 1e-12)
                out_points.append((p + 3.0 * normal, p + 0.9 * normal))
            return point_ids[key]
        for ids in faces:
            cells = [base_bary[t] for t in local_tris] if subdivided else [np.eye(3)]
            for cell in cells:
                poly = [b.copy() for b in cell]
                # Predicate returns signed margin; identify its inside side.
                # Boundary crossing is linearized on each source subtriangle.
                sample = [predicate(centerline(b)) for b in poly]
                if max(sample) < 0:
                    continue
                if min(sample) < 0:
                    poly = _field_clip(poly, lambda b: predicate(centerline(b)), True)
                if len(poly) < 3:
                    continue
                for j in range(1, len(poly) - 1):
                    tri_b = [poly[0], poly[j], poly[j + 1]]
                    tri = [vertex(b) for b in tri_b]
                    if len(set(tri)) == 3:
                        out_faces.append(tri)
                        out_mats.append(material(centerline(np.mean(tri_b, axis=0)))
                                        if callable(material) else material)
        if not out_faces:
            return
        outer = np.asarray([p[0] for p in out_points], np.float64)
        inner = np.asarray([p[1] for p in out_points], np.float64)
        of = np.asarray(out_faces, np.int64)
        # Close every panel by a true 2.1 mm inner skin and perimeter walls.
        edge_count = {}
        for tri in of:
            for x, y in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                e = (min(x, y), max(x, y))
                edge_count[e] = edge_count.get(e, 0) + 1
        count = len(outer)
        all_v = np.vstack((outer, inner))
        all_f = [list(t) for t in of]
        all_f.extend([[int(t[0] + count), int(t[2] + count), int(t[1] + count)] for t in of])
        all_m = list(out_mats) + list(out_mats)
        for (x, y), uses in edge_count.items():
            if uses == 1:
                all_f.extend(([x, y, y + count], [x, y + count, x + count]))
                all_m.extend([2, 2])
        components.append((all_v, np.asarray(all_f, np.int64), np.asarray(all_m, np.uint8)))

    # Side-symmetric briefs, with the requested sloped waist and leg edges.
    def brief(p):
        x, y = abs(p[0]), p[1]
        return min(205. - x, y - (45. + .31*x), (-135. + .94*x) - y)
    def brief_material(p):
        x, y = abs(p[0]), p[1]
        edge = min(205. - x, y - (45. + .31*x), (-135. + .94*x) - y)
        return 3 if edge < 6. else 1
    add_region(brief, brief_material, True)

    # Torso, neckline lowered at center and under the arms. Front and back are
    # selected from REST z, not from posed world coordinates.
    def torso(p):
        x, y, z = abs(p[0]), p[1], p[2]
        neckline = 381. + 56. * np.exp(-((x - 76.) / 62.)**2)
        return min(161. - x, y - 300., 420. - y, neckline - y, z)
    def torso_material(p):
        x, y = abs(p[0]), p[1]
        neckline = 381. + 56. * np.exp(-((x - 76.) / 62.)**2)
        return 3 if min(161. - x, y - 300., 420. - y, neckline - y) < 6. else 1
    add_region(torso, torso_material, True)

    # 26 mm shoulder straps, connected front-to-back across the shoulder.
    def strap(p):
        x, y, z = abs(p[0]), p[1], p[2]
        band = 13. - abs(x - 115.5)
        span = min(y - 382., 525. - y)
        frontback = max(z, -30. - z, y - 480.)
        return min(band, span, frontback)
    add_region(strap, 2, True)

    # Narrow upper-arm and forearm cuffs, projected along REST bone axes and
    # guarded by distance from each axis to avoid selecting nearby torso faces.
    for side in ('l', 'r'):
        for start, end, fraction, width in (('uparm', 'lowarm', .78, 20.),
                                              ('lowarm', 'wrist', .79, 25.)):
            a0, a1 = joints[f'{side}_{start}'], joints[f'{side}_{end}']
            axis = a1 - a0
            length = np.linalg.norm(axis)
            axis /= max(length, 1e-12)
            def cuff(p, a0=a0, axis=axis, length=length, fraction=fraction, width=width):
                t = np.dot(p - a0, axis)
                radial = np.linalg.norm(p - a0 - t * axis)
                return min(t - fraction * length, fraction * length + width - t, 115. - radial)
            add_region(cuff, 2, True)

    # Two raised brass spirals. Their signed band is computed on REST XY, then
    # sampled on subdivided original triangles and mapped back by barycentrics.
    phase = np.linspace(0., 3.4 * np.pi, 260)
    radius = np.linspace(5., 60., len(phase))
    curve_x = 70. + radius * np.cos(phase)
    curve_y = 366. + radius * np.sin(phase)
    curve = np.c_[curve_x, curve_y]
    def spiral(p):
        q = np.c_[abs(p[0]), p[1]]
        d2 = np.sum((curve - q) ** 2, axis=1)
        return min(5.0 - np.sqrt(float(np.min(d2))), p[2] - 90.)
    add_region(spiral, 4, True)

    vparts, fparts, mparts = [], [], []
    offset = 0
    for vpart, fpart, mpart in components:
        vparts.append(vpart)
        fparts.append(fpart + offset)
        mparts.append(mpart)
        offset += len(vpart)
    return {'v': np.vstack(vparts), 'f': np.vstack(fparts), 'mat': np.concatenate(mparts)}


def build() -> dict[str, np.ndarray]:
    """Build thick world-millimetre panels from day-bed REST and posed geometry."""
    with np.load(BODY, allow_pickle=False) as archive:
        result = _build(archive)
    if (result['v'].ndim != 2 or result['v'].shape[1] != 3 or
            result['f'].ndim != 2 or result['f'].shape[1] != 3 or
            result['mat'].shape != (len(result['f']),)):
        raise ValueError('invalid generated brocade mesh')
    return result


def render_comparison(path: str | Path | None = None) -> Path:
    """Save three skin-renderer views with the generated cloth z-tested."""
    from PIL import Image
    from opal.skin import skin_render as s

    cloth = build()
    palette = np.array([[92., 29., 103.], [218., 163., 63.],
                        [137., 91., 35.], [225., 173., 74.]])
    panels = []
    for yaw in (0., 35., 70.):
        rgb, body_depth, cam = s.render(yaw, material='clay')
        rgb = np.clip(rgb.astype(np.float32) * [0.74, 0.88, 1.13], 0, 255).astype(np.uint8)
        projected = cloth['v'] @ cam[:3] + cam[3]
        depth, face_ids, bary = s.raster(projected, cloth['f'], rgb.shape[1], rgb.shape[0])
        vertex_normals = s.normals(cloth['v'], cloth['f'])
        valid = (face_ids >= 0) & (depth > body_depth)
        if np.any(valid):
            ids = face_ids[valid]
            tri_normals = vertex_normals[cloth['f'][ids]]
            normal = np.einsum('ij,ijk->ik', bary[valid], tri_normals)
            normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-12)
            light = np.array([-.35, .72, .60])
            illumination = .42 + .58 * np.maximum(normal @ light, 0.)
            colors = palette[cloth['mat'][ids] - 1] * illumination[:, None]
            rgb[valid] = np.clip(colors, 0, 255).astype(np.uint8)
        panels.append(Image.fromarray(rgb).resize((560, 245), Image.Resampling.LANCZOS))
    sheet = Image.new('RGB', (1680, 245), (14, 15, 23))
    for i, panel in enumerate(panels):
        sheet.paste(panel, (i * 560, 0))
    output = Path(path) if path is not None else Path(__file__).resolve().parent / 'comparison.jpg'
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=95, subsampling=0)
    return output
