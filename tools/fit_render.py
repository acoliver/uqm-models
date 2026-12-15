"""Render a built human in its rest pose for shape fitting (Blender, headless).

    blender -b human.blend -P fit_render.py -- <out_dir> [--rest] [--head]

Writes <out_dir>/model_front.png and model_side.png (whole figure, orthographic, white background, flat light,
the figure filling the frame height like the reference sheet) and, with --head, head_front.png and head_side.png
(head and neck), plus fit_cams.json with each camera so pixels map back to world coordinates. --rest clears the
pose so the figure stands in the rig's rest A-pose, the pose the shape fit compares against.
"""
import json
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

a = sys.argv[sys.argv.index("--") + 1:]
out = a[0]
os.makedirs(out, exist_ok=True)
rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
if "--rest" in a:
    for pb in rig.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    rig.rotation_euler = (0, 0, 0)
    rig.location = (0, 0, 0)
sc = bpy.context.scene
for o in bpy.data.objects:
    if o.type == "MESH" and (o.parent is None or o.parent.type != "ARMATURE") and o.get("pose_prop") is not None:
        o.hide_render = True
    if o.type == "LIGHT":
        o.hide_render = True
if "--arms" in a:
    # hang the arms at the reference's angles so silhouettes compare like for like
    ref = json.load(open(a[a.index("--arms") + 1]))["arm_angles"]
    bpy.context.view_layer.update()
    for side, sgn in (("l", 1), ("r", -1)):
        for bone, key in ((f"upperarm_{side}", "uarm"), (f"lowerarm_{side}", "farm")):
            pb = rig.pose.bones[bone]
            bpy.context.view_layer.update()
            cur = (rig.matrix_world @ pb.tail) - (rig.matrix_world @ pb.head)
            t = math.radians(ref[key])
            # the character's left is +X in MPFB; the arm hangs down (-Z) and out by the reference angle
            want = Vector((sgn * math.sin(t), cur.y / max(cur.length, 1e-6) * 0.0, -math.cos(t))).normalized()
            q = cur.normalized().rotation_difference(want)
            mw = rig.matrix_world @ pb.matrix
            loc = mw.translation.copy()
            m3 = q.to_matrix() @ mw.to_3x3()
            nm = m3.to_4x4()
            nm.translation = loc
            pb.matrix = rig.matrix_world.inverted() @ nm
            bpy.context.view_layer.update()
bpy.context.view_layer.update()

# bounds of the figure (evaluated meshes parented to the rig)
dg = bpy.context.evaluated_depsgraph_get()
lo = Vector((1e9, 1e9, 1e9))
hi = -lo
for o in bpy.data.objects:
    if o.type != "MESH" or o.hide_render or o.parent is not rig:
        continue
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    for v in me.vertices:
        p = ev.matrix_world @ v.co
        lo = Vector(map(min, lo, p))
        hi = Vector(map(max, hi, p))
    ev.to_mesh_clear()
w = sc.world or bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
bg = w.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (1, 1, 1, 1)
bg.inputs["Strength"].default_value = 1.0
sc.render.engine = "BLENDER_EEVEE_NEXT"
sc.view_settings.view_transform = "Standard"
sc.render.film_transparent = False
sc.render.image_settings.file_format = "PNG"
ld = bpy.data.lights.new("fit_sun", "SUN")
ld.energy = 2.5
sun = bpy.data.objects.new("fit_sun", ld)
sc.collection.objects.link(sun)
cams = {}


def shoot(name, centre, size, yaw_deg, res):
    cd = bpy.data.cameras.new(name)
    cd.type = "ORTHO"
    cd.ortho_scale = size
    cam = bpy.data.objects.new(name, cd)
    sc.collection.objects.link(cam)
    yaw = math.radians(yaw_deg)
    d = Vector((math.sin(yaw), -math.cos(yaw), 0))  # direction from the figure toward the camera
    cam.location = centre + d * 10
    cam.rotation_euler = (math.radians(90), 0, yaw)
    sun.rotation_euler = cam.rotation_euler
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.filepath = os.path.join(out, name + ".png")
    bpy.ops.render.render(write_still=True)
    cams[name] = {"centre": list(centre), "ortho_scale": size, "yaw": yaw_deg, "res": list(res)}


H = hi.z - lo.z
c = (lo + hi) / 2
# front: the figure faces -Y; side: camera on -X looking +X shows the profile facing image-left
shoot("model_front", Vector((c.x, c.y, c.z)), H * 1.04, 0, (800, 1040))
shoot("model_side", Vector((c.x, c.y, c.z)), H * 1.04, -90, (800, 1040))
if "--head" in a:
    hb = rig.pose.bones["head"]
    hc = rig.matrix_world @ ((hb.head + hb.tail) / 2)
    shoot("head_front", hc + Vector((0, 0, -0.05)), 0.42, 0, (1024, 1024))
    shoot("head_side", hc + Vector((0, 0, -0.05)), 0.42, -90, (1024, 1024))
json.dump({"lo": list(lo), "hi": list(hi), "cams": cams}, open(os.path.join(out, "fit_cams.json"), "w"), indent=1)
print("FIT_RENDER", out, "height %.3f" % H, flush=True)

if "--verts" in a:
    # rest-pose world positions of the body mesh (armature applied, other modifiers off) for the face fit
    import numpy as np
    body = next(o for o in bpy.data.objects if o.type == "MESH" and o.vertex_groups.get("body")
                and any(m.type == "ARMATURE" for m in o.modifiers))
    saved = [(m, m.show_viewport) for m in body.modifiers]
    for m, _ in saved:
        m.show_viewport = m.type == "ARMATURE"
    bpy.context.view_layer.update()
    ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    co = np.array([(ev.matrix_world @ v.co)[:] for v in me.vertices])
    nrm = np.array([(ev.matrix_world.to_3x3() @ v.normal)[:] for v in me.vertices])
    ev.to_mesh_clear()
    gi = {g.name: g.index for g in body.vertex_groups}
    inb = np.zeros(len(co), bool)
    head = np.zeros(len(co))
    for v in body.data.vertices:
        for g in v.groups:
            if g.group == gi["body"] and g.weight > 0:
                inb[v.index] = True
            if g.group == gi.get("head") and g.weight > head[v.index]:
                head[v.index] = g.weight
    tris = np.array([t.vertices[:] for t in body.data.loop_triangles]) if body.data.loop_triangles else None
    if tris is None:
        body.data.calc_loop_triangles()
        tris = np.array([t.vertices[:] for t in body.data.loop_triangles])
    np.savez(os.path.join(out, "verts.npz"), co=co, nrm=nrm, body=inb, head=head, tris=tris)
    print("FIT_RENDER verts", len(co), flush=True)
