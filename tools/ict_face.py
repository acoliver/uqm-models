"""A talking head that looks like the concept: the ICT-FaceKit scanned head (fitted identity, real mouth socket, gums,
teeth, eyeballs and 53 ARKit expressions) with the concept photo projected onto its face.

1. Blender:  blender -b -P ict_face.py -- render <coeffs.json> <dir>
     clay front render (dir/front.png) and dir/verts.npz: every vertex projected to front pixels, plus visibility.
2. venv:     python ict_face.py warp <dir> <photo.png>
     MediaPipe face landmarks on the render and on the photo; a smoothed thin-plate map from render pixels to photo
     pixels, applied to every vertex, so the photo's eyes, nose and mouth land on the head's eyes, nose and mouth.
     Writes dir/photo_uv.npz.
3. Blender:  blender -b -P ict_face.py -- show <coeffs.json> <dir> <photo.png> <out_prefix> [--blend out.blend]
     builds the textured head with expression shape keys and renders front neutral, mouth open, blink and a
     three-quarter view for comparison.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ict_head  # noqa: E402

RES = 1024
SKIN_PARTS = ("face", "head")
EYE_PARTS = ("eye_l", "eye_r")


def blender_args():
    return sys.argv[sys.argv.index("--") + 1:]


def setup(coeffs_path, parts):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    c = json.load(open(coeffs_path))["identity"] if coeffs_path != "none" else []
    V = ict_head.shaped(c)
    ob, remap = ict_head.build_object(V, parts=parts)
    return ob, V, remap


def front_camera(ob):
    import bpy
    from mathutils import Vector
    idx = np.array(ob["ict_index"])
    co = np.array([v.co[:] for v in ob.data.vertices])
    a, b = ict_head.PARTS["face"]
    face = co[(idx >= a) & (idx <= b)]
    lo, hi = face.min(0), face.max(0)
    ctr = (lo + hi) / 2
    size = float(max(hi[0] - lo[0], hi[2] - lo[2])) * 1.35
    cam = bpy.data.objects.new("front", bpy.data.cameras.new("front"))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = size
    cam.location = Vector((ctr[0], lo[1] - 1.0, ctr[2]))
    cam.rotation_euler = (np.pi / 2, 0, 0)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam, ctr, size


def to_pixels(co, ctr, size):
    """Ortho front camera looking along +Y: image x = world x, image up = world z."""
    px = (co[:, 0] - ctr[0]) / size * RES + RES / 2
    py = RES / 2 - (co[:, 2] - ctr[2]) / size * RES
    return np.c_[px, py]


def cmd_render(coeffs, out):
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    os.makedirs(out, exist_ok=True)
    ob, V, _ = setup(coeffs, ("face", "head", "eye_l", "eye_r", "lash_l", "lash_r"))
    me = ob.data
    for name, rgb, rough in (("skin", (0.62, 0.42, 0.32), 0.6), ("sclera", (0.85, 0.83, 0.8), 0.2),
                             ("iris", (0.08, 0.1, 0.14), 0.2), ("lash", (0.03, 0.02, 0.015), 0.6)):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bs = m.node_tree.nodes["Principled BSDF"]
        bs.inputs["Base Color"].default_value = (*rgb, 1)
        bs.inputs["Roughness"].default_value = rough
        me.materials.append(m)
    idx = np.array(ob["ict_index"])
    part = np.zeros(26719, int)
    for p in EYE_PARTS:
        a, b = ict_head.PARTS[p]
        part[a:b + 1] = 1
    for a, b in ict_head.IRIS:
        part[a:b + 1] = 2
    for p in ("lash_l", "lash_r"):
        a, b = ict_head.PARTS[p]
        part[a:b + 1] = 3
    for poly in me.polygons:
        poly.material_index = int(part[idx[poly.vertices[0]]])
        poly.use_smooth = True
    sc = bpy.context.scene
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 2.5
    sun.rotation_euler = (np.radians(70), 0, 0)
    sc.collection.objects.link(sun)
    cam, ctr, size = front_camera(ob)
    sc.render.engine = "BLENDER_EEVEE_NEXT"
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x = sc.render.resolution_y = RES
    sc.render.filepath = os.path.join(out, "front.png")
    bpy.ops.render.render(write_still=True)
    co = np.array([v.co[:] for v in me.vertices])
    pix = to_pixels(co, ctr, size)
    # visibility from the camera: ray from in front of each vertex back toward it
    tree = BVHTree.FromObject(ob, bpy.context.evaluated_depsgraph_get())
    vis = np.zeros(len(co), bool)
    for i, p in enumerate(co):
        start = Vector((p[0], p[1] - 2.0, p[2]))
        hit = tree.ray_cast(start, Vector((0, 1, 0)), 3.0)
        vis[i] = hit[0] is not None and (hit[0] - Vector(p)).length < 0.002
    nrm = np.array([v.normal[:] for v in me.vertices])
    np.savez(os.path.join(out, "verts.npz"), pix=pix, vis=vis, facing=-nrm[:, 1], ict_index=idx,
             ctr=ctr, size=size)
    print("ICT_FACE rendered", out, "visible", int(vis.sum()), flush=True)


def mp_landmarks(path):
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    import fit_measure
    model = fit_measure.MODELS + "face_landmarker.task"
    opts = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=os.path.abspath(model)),
                                        num_faces=1)
    det = vision.FaceLandmarker.create_from_options(opts)
    img = mp.Image.create_from_file(path)
    r = det.detect(img)
    if not r.face_landmarks:
        raise SystemExit("no face in " + path)
    return np.array([[p.x * img.width, p.y * img.height] for p in r.face_landmarks[0]]), (img.width, img.height)


def cmd_warp(out, photo):
    from scipy.interpolate import RBFInterpolator
    d = np.load(os.path.join(out, "verts.npz"))
    a, _ = mp_landmarks(os.path.join(out, "front.png"))
    b, (W, H) = mp_landmarks(photo)
    a, b = a[:468], b[:468]
    # similarity first (scale, rotation, shift), then a smooth residual warp
    ma, mb = a.mean(0), b.mean(0)
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd(A.T @ B)
    R = (U @ Vt).T
    s = S.sum() / (A ** 2).sum()
    sim = lambda p: (s * (R @ (p - ma).T)).T + mb  # noqa: E731
    res = RBFInterpolator(a, b - sim(a), kernel="thin_plate_spline", smoothing=40.0)
    pix = d["pix"]
    tgt = sim(pix) + res(pix)
    err = np.linalg.norm(sim(a) + res(a) - b, axis=1)
    uv = np.c_[tgt[:, 0] / W, 1 - tgt[:, 1] / H]
    # the photo's eye openings (MediaPipe eye contours) in uv, so lid skin never samples the iris or white
    EYE_L = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    EYE_R = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
    eyes = [np.c_[b[e, 0] / W, 1 - b[e, 1] / H] for e in (EYE_L, EYE_R)]
    np.savez(os.path.join(out, "photo_uv.npz"), uv=uv, vis=d["vis"], facing=d["facing"], eye_l=eyes[0],
             eye_r=eyes[1])
    eye = np.linalg.norm(b[33] - b[263])
    print("ICT_FACE warp: landmark residual median %.1f px (%.1f%% of eye span), photo %dx%d" % (
        np.median(err), 100 * np.median(err) / eye, W, H), flush=True)


def inside_poly(pts, poly):
    """Even-odd point-in-polygon test for an (N, 2) array (no matplotlib in Blender's Python)."""
    x, y = pts[:, 0], pts[:, 1]
    res = np.zeros(len(pts), bool)
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        cross = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-12) + x1)
        res ^= cross
    return res


def cmd_show(coeffs, out, photo, prefix, blend=None):
    import bpy
    from mathutils import Vector
    # no ICT lash shells: they render as solid black bands, and the photo already carries the lashes
    ob, V, remap = setup(coeffs, ("face", "head", "socket", "gums", "teeth", "eye_l", "eye_r"))
    me = ob.data
    idx = np.array(ob["ict_index"])
    d = np.load(os.path.join(out, "photo_uv.npz"))
    full_index = np.load(os.path.join(out, "verts.npz"))["ict_index"]
    pos = {int(g): k for k, g in enumerate(full_index)}
    # expressions as shape keys
    ob.shape_key_add(name="Basis")
    for name, delta in ict_head.expressions().items():
        k = ob.shape_key_add(name=name, from_mix=False)
        D = delta[idx] * 0.01
        D = np.c_[D[:, 0], -D[:, 2], D[:, 1]]
        base = np.array([v.co[:] for v in me.vertices])
        k.data.foreach_set("co", (base + D).ravel())
    # photo UVs on face, head and eyes; weight by how squarely the camera saw the vertex
    uvp = me.uv_layers.new(name="photo")
    wgt = np.zeros(len(me.vertices))
    for vi, g in enumerate(idx):
        k = pos.get(int(g))
        if k is not None and d["vis"][k]:
            wgt[vi] = np.clip((d["facing"][k] - 0.15) / 0.35, 0, 1)
    # below the chin the photo shows the collar and its shadow, stretched down the neck: fade it out there so the
    # neck takes the plain skin colour and meets the body's neck without a ragged band
    fa, fb = ict_head.PARTS["face"]
    allco = np.array([v.co[:] for v in me.vertices])
    facev = (idx >= fa) & (idx <= fb)
    front = facev & (np.abs(allco[:, 0]) < 0.01) & (allco[:, 1] < np.median(allco[facev, 1]) - 0.02)
    chin_z = float(allco[front, 2].min()) if front.any() else float(allco[:, 2].min())
    t = np.clip((allco[:, 2] - (chin_z - 0.012)) / 0.02, 0, 1)
    wgt *= t * t * (3 - 2 * t)
    print("ICT_FACE chin z %.3f; photo faded below it" % chin_z, flush=True)
    # surfaces the camera could not see but that sit next to seen ones (inner lips, lid rims, nostrils) take the
    # photo colour of the nearest seen vertex; farther ones (sides and back of the head) keep the skin fallback
    from mathutils.kdtree import KDTree
    co = np.array([v.co[:] for v in me.vertices])
    seen = [vi for vi in range(len(idx)) if wgt[vi] > 0.5]
    kd = KDTree(len(seen))
    for j, vi in enumerate(seen):
        kd.insert(co[vi], j)
    kd.balance()
    vuv = np.zeros((len(idx), 2))
    for vi, g in enumerate(idx):
        k = pos.get(int(g))
        if k is not None and wgt[vi] > 0:
            vuv[vi] = d["uv"][k]
        else:
            _, j, dist = kd.find(co[vi])
            vuv[vi] = d["uv"][pos[int(idx[seen[j]])]]
            if dist < 0.012 and co[vi][2] > chin_z:
                wgt[vi] = 1.0
    vuv[wgt > 0] = vuv[wgt > 0]
    for vi in range(len(idx)):
        k = pos.get(int(idx[vi]))
        if k is not None and wgt[vi] > 0 and d["vis"][k]:
            vuv[vi] = d["uv"][k]
    # skin (not eyeball) whose photo position falls inside a photo eye opening is moved out past the nearest edge
    # of that opening; otherwise the lower lid and the lid rims show a blurred second iris
    eyeball = np.zeros(26719, bool)
    for p in EYE_PARTS:
        a, b = ict_head.PARTS[p]
        eyeball[a:b + 1] = True
    moved = 0
    if "eye_l" in d.files:
        for poly_uv in (d["eye_l"], d["eye_r"]):
            ctr = poly_uv.mean(0)
            inside = inside_poly(vuv, poly_uv) & ~eyeball[idx]
            for vi in np.where(inside)[0]:
                q = vuv[vi]
                dirn = q - ctr
                n = np.linalg.norm(dirn)
                dirn = dirn / n if n > 1e-9 else np.array([0.0, -1.0])
                t = 0.0
                while inside_poly((ctr + dirn * t)[None], poly_uv)[0] and t < 1.0:
                    t += 0.0005
                vuv[vi] = ctr + dirn * (t + 0.004)
                moved += 1
    print("ICT_FACE lid skin moved out of the photo eyes:", moved, flush=True)
    for poly in me.polygons:
        for li, vi in zip(poly.loop_indices, poly.vertices):
            uvp.data[li].uv = vuv[vi]
    img = bpy.data.images.load(os.path.abspath(photo))
    # skin colour for unseen parts: median of the photo under the visible, squarely seen face
    px = np.array(img.pixels[:]).reshape(img.size[1], img.size[0], 4)
    a, b = ict_head.PARTS["face"]
    sample = []
    for vi, g in enumerate(idx):
        if a <= g <= b and wgt[vi] > 0.9:
            k = pos[int(g)]
            u, v = d["uv"][k]
            x, y = int(u * (img.size[0] - 1)), int(v * (img.size[1] - 1))
            if 0 <= x < img.size[0] and 0 <= y < img.size[1]:
                sample.append(px[y, x, :3])
    skin_rgb = np.median(np.array(sample), axis=0) if sample else np.array([0.5, 0.35, 0.28])
    if img.colorspace_settings.name == "sRGB":  # pixels[] are display values; Base Color wants linear
        skin_rgb = np.where(skin_rgb <= 0.04045, skin_rgb / 12.92, ((skin_rgb + 0.055) / 1.055) ** 2.4)

    attr = me.attributes.new("photo_w", "FLOAT", "POINT")
    attr.data.foreach_set("value", wgt)

    def material(name, rgb=None, photo_mix=False, rough=0.5, emit=0.0):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        bs = nt.nodes["Principled BSDF"]
        bs.inputs["Roughness"].default_value = rough
        col = (*(rgb if rgb is not None else skin_rgb), 1)
        if photo_mix:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = img
            tex.extension = "EXTEND"
            uvn = nt.nodes.new("ShaderNodeUVMap")
            uvn.uv_map = "photo"
            nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
            at = nt.nodes.new("ShaderNodeAttribute")
            at.attribute_name = "photo_w"
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.inputs["A"].default_value = col
            nt.links.new(at.outputs["Fac"], mix.inputs["Factor"])
            nt.links.new(tex.outputs["Color"], mix.inputs["B"])
            nt.links.new(mix.outputs["Result"], bs.inputs["Base Color"])
            # the photo already carries its light: let most of it show as is
            nt.links.new(mix.outputs["Result"], bs.inputs["Emission Color"])
            bs.inputs["Emission Strength"].default_value = emit
        else:
            bs.inputs["Base Color"].default_value = col
        me.materials.append(m)

    material("skin", photo_mix=True, rough=0.55, emit=0.55)
    material("socket", (0.025, 0.004, 0.005), rough=0.95)
    material("gums", (0.22, 0.04, 0.04), rough=0.6)
    material("teeth", (0.62, 0.56, 0.45), rough=0.3)
    material("eye", photo_mix=True, rough=0.1, emit=0.55)
    material("lash", (0.03, 0.02, 0.015), rough=0.6)
    pmat = {"face": 0, "head": 0, "socket": 1, "gums": 2, "teeth": 3, "eye_l": 4, "eye_r": 4, "lash_l": 5, "lash_r": 5}
    part_of = np.zeros(26719, int)
    for p, m in pmat.items():
        a, b = ict_head.PARTS[p]
        part_of[a:b + 1] = m
    for poly in me.polygons:
        poly.material_index = int(part_of[idx[poly.vertices[0]]])
        poly.use_smooth = True
    sc = bpy.context.scene
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.25, 0.25, 0.27, 1)
    for name, rot, e in (("key", (60, 0, -30), 1.6), ("fill", (70, 0, 40), 0.6)):
        l = bpy.data.objects.new(name, bpy.data.lights.new(name, "SUN"))
        l.data.energy = e
        l.rotation_euler = [np.radians(x) for x in rot]
        sc.collection.objects.link(l)
    cam, ctr, size = front_camera(ob)
    cam.data.type = "PERSP"
    cam.data.lens = 85
    cam.location = Vector((ctr[0], ctr[1] - 0.9, ctr[2]))
    sc.render.engine = "BLENDER_EEVEE_NEXT"
    sc.view_settings.view_transform = "AgX"
    sc.render.resolution_x = sc.render.resolution_y = 768
    kb = me.shape_keys.key_blocks

    def shot(tag, keys, yaw=0.0):
        for k in kb[1:]:
            k.value = 0.0
        for n, v in keys.items():
            if n in kb:
                kb[n].value = v
        r = 0.9
        cam.location = Vector((ctr[0] + r * np.sin(np.radians(yaw)), ctr[1] - r * np.cos(np.radians(yaw)), ctr[2]))
        cam.rotation_euler = (np.pi / 2, 0, np.radians(yaw))
        sc.render.filepath = f"{prefix}_{tag}.png"
        bpy.ops.render.render(write_still=True)

    shot("front", {})
    shot("open", {"jawOpen": 0.25, "mouthFunnel": 0.1})
    shot("ee", {"jawOpen": 0.15, "mouthStretch_L": 0.3, "mouthStretch_R": 0.3})
    shot("blink", {"eyeBlink_L": 1.0, "eyeBlink_R": 1.0, "eyeSquint_L": 0.3, "eyeSquint_R": 0.3})
    shot("q35", {}, yaw=30.0)
    if blend:
        bpy.ops.wm.save_as_mainfile(filepath=blend)
    print("ICT_FACE shown", prefix, "keys", len(kb) - 1, "skin", np.round(skin_rgb, 3), flush=True)


if __name__ == "__main__":
    if "--" in sys.argv:
        a = blender_args()
        if a[0] == "render":
            cmd_render(a[1], a[2])
        elif a[0] == "show":
            cmd_show(a[1], a[2], a[3], a[4], a[a.index("--blend") + 1] if "--blend" in a else None)
    else:
        a = sys.argv[1:]
        if a[0] == "warp":
            cmd_warp(a[1], a[2])
