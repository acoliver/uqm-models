"""Repaint a rigged human's face texture from a photoreal image of the same face (Blender, headless).

Step 1, render:   blender -b human.blend -P face_paint.py -- render <out_dir> [--view front|left|right]
    Renders the head with flat, even light from a recorded orthographic camera:
    <out_dir>/<view>.png (the face as the model draws it now) and <out_dir>/<view>_cam.json.
Step 2 (outside Blender): make <out_dir>/<view>_photo.png, a photoreal version of <view>.png with every feature in the
    same place (generate_image with the render and the concept as inputs, or a local image model).
Step 3, project:  blender -b human.blend -P face_paint.py -- project <out_dir> <skin_out.png> [--views front,...]
    For every texel of the skin texture that the camera sees on the face, the albedo is multiplied by
    photo / render at that pixel. Both images share the camera and the lighting, so the ratio is the change in
    surface colour only (stubble, skin tone, lips, pores); the light is not baked in. The texel's weight falls off
    with the angle to the camera and toward the edge of the face, so the repaint blends into the old skin.
    The result goes to <skin_out.png> in the skin's own UV layout, which every build of the same skin shares
    (human.json "face_texture" loads it).
The texture rides on the mesh, so the face keeps its look when the head turns and the mouth opens; projecting a
photo through a camera at render time would slide off the moving features.
"""
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

VIEWS = {"front": 0.0, "left": 35.0, "right": -35.0}
RES = 1024


def args():
    a = sys.argv[sys.argv.index("--") + 1:]
    return a


def body():
    return next(o for o in bpy.data.objects if o.type == "MESH" and o.vertex_groups.get("body")
                and any(m.type == "ARMATURE" for m in o.modifiers))


def rig_of(o):
    return next(m.object for m in o.modifiers if m.type == "ARMATURE")


def posed(obj, keep_indices=True):
    """World-space bmesh deformed by the armature (and shape keys); other modifiers off so indices match the data."""
    saved = [(m, m.show_viewport) for m in obj.modifiers]
    for m, _ in saved:
        m.show_viewport = m.type == "ARMATURE" or not keep_indices
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.transform(ev.matrix_world)
    ev.to_mesh_clear()
    for m, v in saved:
        m.show_viewport = v
    bpy.context.view_layer.update()
    return bm


def head_frame(o):
    """Centre, up and forward of the head, and its size, from the posed head-bone vertices."""
    rig = rig_of(o)
    hb = rig.pose.bones["head"]
    head = rig.matrix_world @ hb.head
    tail = rig.matrix_world @ hb.tail
    up = (tail - head).normalized()
    g = o.vertex_groups["head"].index
    bm = posed(o)
    ids = [v.index for v in o.data.vertices if any(x.group == g and x.weight > 0.5 for x in v.groups)]
    bm.verts.ensure_lookup_table()
    P = np.array([bm.verts[i].co[:] for i in ids])
    bm.free()
    c = Vector(P.mean(0))
    # forward: the face is toward -Y of the rig in MPFB; take the rig's -Y turned by the head bone
    fwd = (rig.matrix_world.to_3x3() @ hb.matrix.to_3x3() @ Vector((0, 0, 1))).normalized()
    if fwd.dot(rig.matrix_world.to_3x3() @ Vector((0, -1, 0))) < 0:
        fwd = -fwd
    fwd = (fwd - up * fwd.dot(up)).normalized()
    size = float(np.ptp(P @ np.array(up), axis=0))
    return c, up, fwd, size


def setup_camera(view, o):
    c, up, fwd, size = head_frame(o)
    yaw = math.radians(VIEWS[view])
    d = (Matrix.Rotation(yaw, 3, up) @ fwd).normalized()
    cam_d = bpy.data.cameras.new("face_cam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = size * 1.12
    cam = bpy.data.objects.new("face_cam", cam_d)
    bpy.context.scene.collection.objects.link(cam)
    loc = c + d * 1.5 + up * size * 0.02
    # camera looks along -Z with +Y up
    z = d
    x = up.cross(z).normalized()
    y = z.cross(x)
    cam.matrix_world = Matrix((x, y, z)).transposed().to_4x4()
    cam.matrix_world.translation = loc
    bpy.context.scene.camera = cam
    return cam


def flat_light(cam):
    sc = bpy.context.scene
    for ob in [x for x in bpy.data.objects if x.type == "LIGHT"]:
        ob.hide_render = True
    w = sc.world or bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.6, 0.6, 0.6, 1)
    bg.inputs["Strength"].default_value = 0.9
    ld = bpy.data.lights.new("face_key", "AREA")
    ld.size = 3.0
    ld.energy = 120
    lo = bpy.data.objects.new("face_key", ld)
    sc.collection.objects.link(lo)
    lo.matrix_world = cam.matrix_world.copy()
    lo.matrix_world.translation = cam.matrix_world.translation + cam.matrix_world.to_3x3() @ Vector((0, 0.4, 0.5))


def render(out_dir, view):
    o = body()
    sc = bpy.context.scene
    for ob in bpy.data.objects:
        if ob.type == "MESH" and ob.parent is not None and ob.parent.type == "ARMATURE":
            n = ob.name.lower()
            # the face as seen: skin, eyes, brows, lashes and hair; clothes and props hidden
            ob.hide_render = not (ob is o or any(k in n for k in ("high-poly", "eye", "brow", "lash", "hair", "short",
                                                                   "long", "teeth", "tongue")))
        elif ob.type == "MESH":
            ob.hide_render = True
    cam = setup_camera(view, o)
    flat_light(cam)
    sc.render.engine = "BLENDER_EEVEE_NEXT"
    sc.render.resolution_x = sc.render.resolution_y = RES
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = os.path.join(out_dir, f"{view}.png")
    bpy.ops.render.render(write_still=True)
    json.dump({"matrix": [list(r) for r in cam.matrix_world], "ortho_scale": cam.data.ortho_scale, "res": RES},
              open(os.path.join(out_dir, f"{view}_cam.json"), "w"))
    print("FACE_PAINT rendered", sc.render.filepath, flush=True)


def load_rgb(path):
    img = bpy.data.images.load(path)
    W, H = img.size
    px = np.empty(W * H * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(H, W, 4)[..., :3].copy(), W, H


def skin_image(o):
    m = o.data.materials[0]
    for n in m.node_tree.nodes:
        if n.type == "GROUP":
            d = n.node_tree.nodes.get("DiffuseTexture")
            if d is not None and d.image is not None:
                return d.image
    raise SystemExit("no skin diffuse texture found")


def project(out_dir, skin_out, views):
    o = body()
    img = skin_image(o)
    TW, TH = img.size
    tex = np.empty(TW * TH * 4, np.float32)
    img.pixels.foreach_get(tex)
    tex = tex.reshape(TH, TW, 4)
    acc = np.zeros((TH, TW, 3), np.float32)
    wsum = np.zeros((TH, TW), np.float32)

    bm = posed(o)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    others = []
    for ob in bpy.data.objects:  # eyes, brows, lashes, hair occlude the skin behind them
        n = ob.name.lower()
        if ob is not o and ob.type == "MESH" and any(k in n for k in ("high-poly", "eye", "hair", "short", "long")):
            obm = posed(ob, keep_indices=False)
            others.append(BVHTree.FromBMesh(obm))
            print("FACE_PAINT occluder", len(others) - 1, ob.name, flush=True)
            obm.free()
    co = np.array([v.co[:] for v in bm.verts])
    head_g = o.vertex_groups["head"].index
    body_g = o.vertex_groups["body"].index
    w_head = np.zeros(len(co))
    in_body = np.zeros(len(co), bool)
    for v in o.data.vertices:
        for g in v.groups:
            if g.group == head_g:
                w_head[v.index] = g.weight
            if g.group == body_g and g.weight > 0:
                in_body[v.index] = True
    # the occlusion tree holds real skin only: MPFB's helper geometry (hidden by its Mask modifier in renders)
    # floats in front of the face and blocked almost every ray
    sk = bm.copy()
    sk.verts.ensure_lookup_table()
    bmesh.ops.delete(sk, geom=[v for v in sk.verts if not in_body[v.index]], context="VERTS")
    tree = BVHTree.FromBMesh(sk)
    sk.free()
    me = o.data
    me.calc_loop_triangles()
    uvl = me.uv_layers.active.data
    luv = np.empty(len(me.loops) * 2, np.float32)
    uvl.foreach_get("uv", luv)
    luv = luv.reshape(-1, 2) * np.array([TW, TH])

    for view in views:
        photo, PW, PH = load_rgb(os.path.join(out_dir, f"{view}_photo.png"))
        rend, RW, RH = load_rgb(os.path.join(out_dir, f"{view}.png"))
        if (PW, PH) != (RW, RH):
            raise SystemExit(f"{view}: photo is {PW}x{PH}, render is {RW}x{RH}; resize the photo to match")
        cam = json.load(open(os.path.join(out_dir, f"{view}_cam.json")))
        M = Matrix(cam["matrix"])
        Mi = M.inverted()
        s = cam["ortho_scale"]
        cam_dir = (M.to_3x3() @ Vector((0, 0, -1))).normalized()
        # blur both a little so single-pixel misregistration does not draw lines; the ratio carries the colour change
        def blur(a, r=1):
            out = a.copy()
            for ax in (0, 1):
                acc_ = np.zeros_like(out)
                for k in range(-r, r + 1):
                    acc_ += np.roll(out, k, axis=ax)
                out = acc_ / (2 * r + 1)
            return out
        # detail comes from the photo at full resolution; the render is blurred so its own (MakeHuman) detail does
        # not print back in as a negative
        ratio = np.clip((photo + 0.02) / (blur(rend, 2) + 0.02), 0.4, 2.2)

        def skinlike(a):
            # skin: warm hue, some saturation, not dark (hair, brows, pupils) and not the grey background
            mx, mn = a.max(-1), a.min(-1)
            sat = (mx - mn) / np.maximum(mx, 1e-3)
            warm = (a[..., 0] >= a[..., 2])
            return np.clip((sat - 0.12) / 0.12, 0, 1) * np.clip((mx - 0.2) / 0.15, 0, 1) * warm
        # a pixel counts only where both images show skin; where one shows hair or background the ratio is noise
        # (the light patches under the Commander's fringe and the streaks down his cheeks)
        okpix = blur(np.minimum(skinlike(photo), skinlike(rend))[..., None], 3)[..., 0]
        n_tx = 0
        st = {"tri": 0, "region": 0, "facing": 0, "texels": 0, "hidden": 0, "outside": 0}
        for t in me.loop_triangles:
            vi = t.vertices[:]
            st["tri"] += 1
            if not all(in_body[i] for i in vi) or min(w_head[i] for i in vi) < 0.3:
                st["region"] += 1
                continue
            P = co[list(vi)]
            nrm = Vector(np.cross(P[1] - P[0], P[2] - P[0])).normalized()
            # loop triangle winding does not fix the side: orient by the mesh's own (outward) face normal
            if nrm.dot(o.matrix_world.to_3x3() @ t.normal) < 0:
                nrm = -nrm
            facing = -nrm.dot(cam_dir)
            if facing < 0.25:
                st["facing"] += 1
                continue
            uv = luv[list(t.loops[:])]
            x0, y0 = np.floor(uv.min(0)).astype(int)
            x1, y1 = np.ceil(uv.max(0)).astype(int)
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            pts = np.c_[xs.ravel() + 0.5, ys.ravel() + 0.5]
            T = np.array([[uv[0, 0] - uv[2, 0], uv[1, 0] - uv[2, 0]], [uv[0, 1] - uv[2, 1], uv[1, 1] - uv[2, 1]]])
            if abs(np.linalg.det(T)) < 1e-9:
                continue
            l12 = np.linalg.solve(T, (pts - uv[2]).T).T
            bary = np.c_[l12, 1 - l12.sum(1)]
            inside = (bary >= -1e-4).all(1)
            if not inside.any():
                continue
            bary, px_ = bary[inside], pts[inside].astype(int) - 0.5
            X = bary @ P
            # visibility: the first hit from the camera must be this triangle's surface (within 1 mm)
            wts = []
            for k, p in enumerate(X):
                pv = Vector(p)
                origin = pv - cam_dir * 2.0
                hit = tree.ray_cast(origin, cam_dir, 2.1)
                ok = hit[0] is not None and (hit[0] - pv).length < 0.001
                if not ok:
                    st["self_d"] = st.get("self_d", []) + ([round((hit[0] - pv).length * 1000, 1)] if hit[0] is not None and len(st.get("self_d", [])) < 12 else [])
                if ok:
                    for oi, ot in enumerate(others):
                        h2 = ot.ray_cast(origin, cam_dir, (pv - origin).length - 0.0005)
                        if h2[0] is not None:
                            ok = False
                            st[f"occ{oi}"] = st.get(f"occ{oi}", 0) + 1
                            break
                st["texels"] += 1
                if not ok:
                    st["hidden"] += 1
                    wts.append(None)
                    continue
                q = Mi @ pv
                u = (q.x / s + 0.5) * RW
                v = (0.5 - q.y / s) * RH  # image rows run top to bottom
                if not (0 <= u < RW and 0 <= v < RH):
                    st["outside"] += 1
                    wts.append(None)
                    continue
                # Blender image pixels are stored bottom row first
                wts.append((int(u), RH - 1 - int(v)))
            fw = max(0.0, min(1.0, (facing - 0.25) / 0.45)) ** 1.5
            hw = min(1.0, (min(w_head[i] for i in vi) - 0.3) / 0.5)
            for (tx, ty), pp in zip(px_.astype(int), wts):
                if pp is None or not (0 <= tx < TW and 0 <= ty < TH):
                    continue
                w = fw * hw * okpix[pp[1], pp[0]]
                acc[ty, tx] += w * ratio[pp[1], pp[0]]
                wsum[ty, tx] += w
                n_tx += 1
        print(f"FACE_PAINT {view}: {n_tx} texel samples {st}", flush=True)
    bm.free()
    # smooth in texture space (weighted): fills single-texel gaps from the visibility test and softens the edge
    def tblur(a, r=3):
        out = a.copy()
        for ax in (0, 1):
            acc_ = np.zeros_like(out)
            for k in range(-r, r + 1):
                acc_ += np.roll(out, k, axis=ax)
            out = acc_ / (2 * r + 1)
        return out
    # sharp where the texel was seen directly (stubble, pores, lines survive), blurred only to fill the gaps
    acc_b, wsum_b = tblur(acc), tblur(wsum)
    seen = (wsum > 0.05)[..., None]
    acc = np.where(seen, acc, acc_b)
    wsum = np.where(seen[..., 0], wsum, wsum_b)
    have = wsum > 1e-4
    r = np.ones((TH, TW, 3), np.float32)
    r[have] = acc[have] / wsum[have][:, None]
    # the photo's overall skin tone (one ratio per channel, from well-seen texels) applies to the whole skin, so the
    # neck, arms and the parts of the face the camera did not see match the repainted face; the local ratio on top
    # carries only the detail. Without this, unpainted skin stayed lighter and showed as blotches.
    strong = wsum > np.percentile(wsum[have], 50)
    tone = np.median(r[strong], axis=0)
    print(f"FACE_PAINT overall tone ratio {np.round(tone, 3)}", flush=True)
    detail = np.ones_like(r)
    detail[have] = r[have] / tone
    alpha = np.clip(wsum * 1.6, 0, 1)[..., None]
    tex[..., :3] = np.clip(tex[..., :3] * tone, 0, 1)
    r = detail
    # grow the painted ratio one texel into the gutters so UV seams do not show a line
    tex[..., :3] = np.clip(tex[..., :3] * (1 + alpha * (r - 1)), 0, 1)
    out = bpy.data.images.new("face_painted", TW, TH)
    out.pixels.foreach_set(tex.ravel())
    out.filepath_raw = skin_out
    out.file_format = "PNG"
    out.save()
    print("FACE_PAINT wrote", skin_out, "texels", int(have.sum()), flush=True)


def main():
    a = args()
    if a[0] == "render":
        view = a[a.index("--view") + 1] if "--view" in a else "front"
        os.makedirs(a[1], exist_ok=True)
        render(a[1], view)
    elif a[0] == "project":
        views = a[a.index("--views") + 1].split(",") if "--views" in a else ["front"]
        project(a[1], a[2], views)


main()
