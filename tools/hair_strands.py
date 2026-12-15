"""Strand hair for MPFB humans (imported by build_human.py; Blender).

MakeHuman's hair assets are solid shells, which read as a helmet. This grows real hair curves from the scalp:
roots are sampled over the skin the chosen MPFB hair covers (its coverage is right; its shape is not), minus a
hairline set in the description, and each strand climbs off the scalp and lies along a combing direction, with
lengths and combing set per zone (top, front, sides, back). Strands are pulled into clumps and their tips
scattered, which is what makes short hair read as tousled. A thin dark underlayer on the scalp hides the skin
between strands. Spec (human.json "hair_strands"):
  {"count": 26000, "top_cm": 4.5, "front_cm": 5.0, "side_cm": 1.8, "back_cm": 1.6, "hairline_cm": 6.0,
   "comb": [0, 0.8, 0.45], "clumps": 900, "clump": 0.55, "frizz_mm": 2.0, "radius_mm": 0.045,
   "melanin": 0.82, "redness": 0.45, "roughness": 0.32, "seed": 1}
hairline_cm: how far above the eye line the forehead hairline sits.
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def _posed_body(body):
    saved = [(m, m.show_viewport) for m in body.modifiers]
    for m, _ in saved:
        m.show_viewport = m.type == "ARMATURE"
    bpy.context.view_layer.update()
    ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.transform(ev.matrix_world)
    ev.to_mesh_clear()
    for m, v in saved:
        m.show_viewport = v
    bpy.context.view_layer.update()
    return bm


def grow(body, rig, shell, spec, log=print):
    rng = np.random.default_rng(spec.get("seed", 1))
    gi = {g.name: g.index for g in body.vertex_groups}
    n = len(body.data.vertices)
    head_w = np.zeros(n)
    inb = np.zeros(n, bool)
    for v in body.data.vertices:
        for g in v.groups:
            if g.group == gi.get("head"):
                head_w[v.index] = g.weight
            if g.group == gi["body"] and g.weight > 0:
                inb[v.index] = True
    bm = _posed_body(body)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    co = np.array([v.co[:] for v in bm.verts])
    sb = _posed_body(shell)
    stree = BVHTree.FromBMesh(sb)
    sb.free()
    # eye line and face front for the hairline
    eyes = [o for o in bpy.data.objects if o.type == "MESH" and "high-poly" in o.name]
    if eyes:
        eb = _posed_body(eyes[0])
        eye_z = float(np.mean([v.co.z for v in eb.verts]))
        eb.free()
    else:
        eye_z = float(np.percentile(co[head_w > 0.9, 2], 60))
    hb = rig.pose.bones["head"]
    hc = np.array((rig.matrix_world @ ((hb.head + hb.tail) / 2))[:])
    hairline = eye_z + spec.get("hairline_cm", 6.0) / 100
    # the scalp by position around the head centre: the crown and top, the sides above the ears, the back down
    # to the nape; the forehead under the hairline and the ears stay bare (nearness to the MPFB hair shell took
    # in the ears and missed most of the crown)
    rel0 = co - hc
    dirn = rel0 / np.maximum(np.linalg.norm(rel0, axis=1, keepdims=True), 1e-6)
    ear_top = eye_z + spec.get("ear_clear_cm", 2.2) / 100
    nape = eye_z - spec.get("nape_cm", 7.0) / 100
    covered = inb & (head_w > 0.9)
    covered &= (co[:, 2] > ear_top) | ((dirn[:, 1] > 0.55) & (co[:, 2] > nape))
    front = dirn[:, 1] < -0.35
    covered &= ~(front & (co[:, 2] < hairline))
    # scalp faces and area-weighted roots
    # candidate faces: any face touching the scalp region; each root is then tested on its own against a smooth
    # hairline, since keeping or dropping whole faces of this coarse mesh made a jagged, stepped hairline
    faces = [f for f in bm.faces if any(covered[v.index] for v in f.verts) and all(inb[v.index] for v in f.verts)]
    area = np.array([f.calc_area() for f in faces])
    face_ids = set(f.index for f in faces)
    N = int(spec.get("count", 26000))
    pick = rng.choice(len(faces), N, p=area / area.sum())
    roots = np.zeros((N, 3))
    nrm = np.zeros((N, 3))
    for k, fi in enumerate(pick):
        f = faces[fi]
        vs = [np.array(v.co[:]) for v in f.verts]
        # random point in a triangle fan of the face
        t = rng.integers(1, len(vs) - 1)
        a, b = rng.random(2)
        if a + b > 1:
            a, b = 1 - a, 1 - b
        roots[k] = vs[0] + a * (vs[t] - vs[0]) + b * (vs[t + 1] - vs[0])
        nrm[k] = np.array(f.normal[:])
    # smooth hairline: in front the hairline height rises toward the temples (a slight M), with a little noise;
    # at the sides the hair stops above the ear, at the back above the nape
    relr = roots - hc
    dr = relr / np.maximum(np.linalg.norm(relr, axis=1, keepdims=True), 1e-6)
    temple = spec.get("temple_cm", 1.2) / 100 * np.clip(np.abs(dr[:, 0]) / 0.6, 0, 1) ** 1.5
    jitter = rng.normal(0, spec.get("hairline_jitter_mm", 2.0) / 1000, N)
    ok = np.ones(N, bool)
    ok &= ~((dr[:, 1] < -0.3) & (roots[:, 2] < hairline + temple + jitter))
    ok &= (roots[:, 2] > ear_top + jitter) | ((dr[:, 1] > 0.5) & (roots[:, 2] > nape + jitter))
    roots, nrm = roots[ok], nrm[ok]
    N = len(roots)
    log("hair: %d scalp vertices, %d faces, %d strands, hairline %.1f cm above the eyes"
        % (covered.sum(), len(faces), N, spec.get("hairline_cm", 6.0)))
    btree = BVHTree.FromBMesh(bm)
    # zones from the root normal: top (up), sides, back; and the fringe over the forehead
    rel = roots - hc
    up = np.clip(nrm[:, 2], 0, 1)
    side = np.clip(np.abs(nrm[:, 0]) * 1.3 - 0.3, 0, 1)
    back = np.clip(nrm[:, 1] * 1.3 - 0.2, 0, 1)
    fr = np.clip(-nrm[:, 1] * 1.5 - 0.2, 0, 1) * np.clip(up * 2, 0, 1)
    cm = 0.01
    L = (spec.get("top_cm", 4.5) * up + spec.get("side_cm", 1.8) * side + spec.get("back_cm", 1.6) * back
         + spec.get("front_cm", 5.0) * fr) / np.maximum(up + side + back + fr, 1e-3) * cm
    L *= rng.uniform(0.75, 1.2, N)
    comb = np.array(spec.get("comb", [0, 0.8, 0.45]), float)
    # combing direction: the top is swept back and up off the forehead; sides and back lie down and back
    D = np.zeros((N, 3))
    D += comb[None, :] * up[:, None]
    D += np.array([0, 0.45, -0.9])[None, :] * side[:, None]
    D += np.array([0, 0.15, -1.0])[None, :] * back[:, None]
    D[:, 0] += np.sign(rel[:, 0]) * 0.25 * up  # a little parting outward
    D += rng.normal(0, 0.25, D.shape)
    SEG = 8
    P = np.zeros((N, SEG + 1, 3))
    P[:, 0] = roots
    for s in range(SEG):
        t = s / SEG
        lift = spec.get("lift", 0.85) * (1 - t) ** 1.5  # stands off the scalp at the root, then lies along the comb
        dt = D - nrm * (D * nrm).sum(1, keepdims=True)
        dt /= np.maximum(np.linalg.norm(dt, axis=1, keepdims=True), 1e-6)
        step = dt * (1 - lift) + nrm * lift
        step += np.array([0, 0, -0.25]) * t * (L[:, None] / 0.05)  # long strands droop
        step /= np.linalg.norm(step, axis=1, keepdims=True)
        P[:, s + 1] = P[:, s] + step * (L / SEG)[:, None]
    # keep every point at least 2 mm off the skin (the comb would push strands into a curved scalp)
    for k in range(N):
        for s in range(1, SEG + 1):
            hit = btree.find_nearest(Vector(P[k, s]))
            if hit[0] is not None:
                d = Vector(P[k, s]) - hit[0]
                if d.length < 0.002 or d.dot(hit[1]) < 0:
                    P[k, s] = np.array((hit[0] + hit[1] * 0.002)[:])
    # clumps: strands share the shape of their clump's mean, more toward the tip
    K = int(spec.get("clumps", 900))
    ci = rng.choice(N, K, replace=False)
    cen = roots[ci]
    lab = np.zeros(N, int)
    for c0 in range(0, N, 5000):
        lab[c0:c0 + 5000] = np.argmin(((roots[c0:c0 + 5000, None, :] - cen[None]) ** 2).sum(-1), axis=1)
    off = P - P[:, :1]
    mean_off = np.zeros((K, SEG + 1, 3))
    cnt = np.bincount(lab, minlength=K)
    np.add.at(mean_off, lab, off)
    mean_off /= np.maximum(cnt, 1)[:, None, None]
    w = (np.linspace(0, 1, SEG + 1) ** 1.5 * spec.get("clump", 0.55))[None, :, None]
    P = P[:, :1] + off * (1 - w) + mean_off[lab] * w
    P += rng.normal(0, spec.get("frizz_mm", 2.0) / 1000, P.shape) * np.linspace(0, 1, SEG + 1)[None, :, None] ** 2
    bm.free()
    # curves object
    cv = bpy.data.hair_curves.new("Human.strands")
    cv.add_curves([SEG + 1] * N)
    cv.points.foreach_set("position", P.reshape(-1).astype(np.float32))
    rad = spec.get("radius_mm", 0.045) / 1000
    r = np.tile(np.linspace(1.0, 0.35, SEG + 1), N) * rad
    if "radius" not in cv.attributes:
        cv.attributes.new("radius", "FLOAT", "POINT")
    cv.attributes["radius"].data.foreach_set("value", r.astype(np.float32))
    ob = bpy.data.objects.new("Human.strands", cv)
    bpy.context.scene.collection.objects.link(ob)
    mat = bpy.data.materials.new("Human.strands")
    mat.use_nodes = True
    nt = mat.node_tree
    for nd in list(nt.nodes):
        if nd.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(nd)
    hb_ = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    hb_.parametrization = "MELANIN"
    hb_.inputs["Melanin"].default_value = spec.get("melanin", 0.82)
    hb_.inputs["Melanin Redness"].default_value = spec.get("redness", 0.45)
    hb_.inputs["Roughness"].default_value = spec.get("roughness", 0.32)
    hb_.inputs["Random Roughness"].default_value = 0.25
    hb_.inputs["Random Color"].default_value = 0.15
    nt.links.new(hb_.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    cv.materials.append(mat)
    # dark underlayer over the scalp so skin does not show between strands
    ub = bmesh.new()
    pb = _posed_body(body)
    pb.faces.ensure_lookup_table()
    keep = face_ids
    vmap = {}
    for f in pb.faces:
        if f.index not in keep:
            continue
        idx = []
        for v in f.verts:
            if v.index not in vmap:
                vmap[v.index] = ub.verts.new(v.co + v.normal * 0.0008)
            idx.append(vmap[v.index])
        ub.faces.new(idx)
    pb.free()
    um = bpy.data.meshes.new("Human.scalp")
    ub.to_mesh(um)
    ub.free()
    uo = bpy.data.objects.new("Human.scalp", um)
    bpy.context.scene.collection.objects.link(uo)
    smat = bpy.data.materials.new("Human.scalp")
    smat.use_nodes = True
    b = smat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.035, 0.02, 0.012, 1)
    b.inputs["Roughness"].default_value = 0.8
    um.materials.append(smat)
    for o in (ob, uo):
        mw = o.matrix_world.copy()
        o.parent = rig
        o.parent_type = "BONE"
        o.parent_bone = "head"
        o.matrix_world = mw
    log("hair: strands %.1f to %.1f cm" % (L.min() * 100, L.max() * 100))
    return ob, uo


def grow_on_shell(body, rig, shell, spec, log=print):
    """Hair cap plus strands: keep the MakeHuman shell as a matte base (clean coverage and hairline) and root short
    strands on its outward-facing surface, combed back and up, so the hair gets a tousled texture and a soft
    silhouette instead of a helmet. No scalp underlayer is needed, so there is no hard edge to show."""
    rng = np.random.default_rng(spec.get("seed", 1))
    hb = rig.pose.bones["head"]
    hc = np.array((rig.matrix_world @ ((hb.head + hb.tail) / 2))[:])
    eyes = [o for o in bpy.data.objects if o.type == "MESH" and "high-poly" in o.name]
    eb = _posed_body(eyes[0])
    eye_z = float(np.mean([v.co.z for v in eb.verts]))
    eb.free()
    if spec.get("hairline_cm"):
        # raise the cap's front edge: cut front-facing cap faces below the hairline (rising toward the temples)
        import bmesh as _bm
        mw = shell.matrix_world
        bmc = _bm.new()
        bmc.from_mesh(shell.data)
        kill = []
        for f in bmc.faces:
            c = np.array((mw @ f.calc_center_median())[:])
            d = (c - hc) / max(np.linalg.norm(c - hc), 1e-6)
            line = eye_z + spec["hairline_cm"] / 100 + spec.get("temple_cm", 1.0) / 100 * min(1, abs(d[0]) / 0.6) ** 1.5
            if d[1] < -0.25 and c[2] < line:
                kill.append(f)
        _bm.ops.delete(bmc, geom=kill, context="FACES")
        bmc.to_mesh(shell.data)
        bmc.free()
        shell.data.update()
        log("hair: cap front cut at %.1f cm above the eyes (%d faces)" % (spec["hairline_cm"], len(kill)))
    sb = _posed_body(shell)
    sb.faces.ensure_lookup_table()
    faces, area = [], []
    for f in sb.faces:
        c = np.array(f.calc_center_median()[:])
        out = np.dot(np.array(f.normal[:]), (c - hc) / max(np.linalg.norm(c - hc), 1e-6))
        if out > 0.2:
            faces.append(f)
            area.append(f.calc_area())
    area = np.array(area)
    N = int(spec.get("count", 30000))
    pick = rng.choice(len(faces), N, p=area / area.sum())
    roots, nrm = np.zeros((N, 3)), np.zeros((N, 3))
    for k, fi in enumerate(pick):
        vs = [np.array(v.co[:]) for v in faces[fi].verts]
        t = rng.integers(1, len(vs) - 1)
        a, b = rng.random(2)
        if a + b > 1:
            a, b = 1 - a, 1 - b
        roots[k] = vs[0] + a * (vs[t] - vs[0]) + b * (vs[t + 1] - vs[0])
        nrm[k] = np.array(faces[fi].normal[:])
    stree = BVHTree.FromBMesh(sb)
    up = np.clip(nrm[:, 2], 0, 1)
    L = (spec.get("top_cm", 3.0) * up + spec.get("side_cm", 1.2) * (1 - up)) / 100 * rng.uniform(0.6, 1.25, N)
    comb = np.array(spec.get("comb", [0, 0.7, 0.7]), float)
    D = comb[None, :] * up[:, None] + np.array([0, 0.4, -0.9])[None, :] * (1 - up[:, None])
    # the front of the cap is swept up and back off the forehead, never down over it
    fr = np.clip(-nrm[:, 1] * 1.5 - 0.2, 0, 1)
    D = D * (1 - fr[:, None]) + np.array([0, 0.5, 0.9])[None, :] * fr[:, None]
    D[:, 0] += np.sign(roots[:, 0] - hc[0]) * 0.3
    D += rng.normal(0, spec.get("mess", 0.45), D.shape)
    SEG = 6
    P = np.zeros((N, SEG + 1, 3))
    P[:, 0] = roots - nrm * 0.001
    for s in range(SEG):
        t = s / SEG
        dt = D - nrm * (D * nrm).sum(1, keepdims=True)
        dt /= np.maximum(np.linalg.norm(dt, axis=1, keepdims=True), 1e-6)
        step = dt * (1 - spec.get("lift", 0.45) * (1 - t)) + nrm * spec.get("lift", 0.45) * (1 - t)
        step /= np.linalg.norm(step, axis=1, keepdims=True)
        P[:, s + 1] = P[:, s] + step * (L / SEG)[:, None]
    for k in range(N):  # keep strands outside the cap
        for s in range(1, SEG + 1):
            hit = stree.find_nearest(Vector(P[k, s]))
            if hit[0] is not None and (Vector(P[k, s]) - hit[0]).dot(hit[1]) < 0.0008:
                P[k, s] = np.array((hit[0] + hit[1] * 0.0008)[:])
    P += rng.normal(0, spec.get("frizz_mm", 1.5) / 1000, P.shape) * np.linspace(0, 1, SEG + 1)[None, :, None] ** 2
    sb.free()
    cv = bpy.data.hair_curves.new("Human.strands")
    cv.add_curves([SEG + 1] * N)
    cv.points.foreach_set("position", P.reshape(-1).astype(np.float32))
    if "radius" not in cv.attributes:
        cv.attributes.new("radius", "FLOAT", "POINT")
    r = np.tile(np.linspace(1.0, 0.3, SEG + 1), N) * spec.get("radius_mm", 0.05) / 1000
    cv.attributes["radius"].data.foreach_set("value", r.astype(np.float32))
    ob = bpy.data.objects.new("Human.strands", cv)
    bpy.context.scene.collection.objects.link(ob)
    mat = bpy.data.materials.new("Human.strands")
    mat.use_nodes = True
    nt = mat.node_tree
    for nd in list(nt.nodes):
        if nd.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(nd)
    hbsdf = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    hbsdf.parametrization = "MELANIN"
    hbsdf.inputs["Melanin"].default_value = spec.get("melanin", 0.8)
    hbsdf.inputs["Melanin Redness"].default_value = spec.get("redness", 0.4)
    hbsdf.inputs["Roughness"].default_value = spec.get("roughness", 0.4)
    hbsdf.inputs["Random Color"].default_value = 0.2
    nt.links.new(hbsdf.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    cv.materials.append(mat)
    # the cap: matte, dark brown, no plastic sheen
    for m in shell.data.materials:
        if m and m.use_nodes:
            bs = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bs:
                bs.inputs["Roughness"].default_value = 0.75
                if "Specular IOR Level" in bs.inputs:
                    bs.inputs["Specular IOR Level"].default_value = 0.15
                if "Coat Weight" in bs.inputs:
                    bs.inputs["Coat Weight"].default_value = 0.0
    mw = ob.matrix_world.copy()
    ob.parent = rig
    ob.parent_type = "BONE"
    ob.parent_bone = "head"
    ob.matrix_world = mw
    log("hair: %d strands on the cap, %.1f to %.1f cm" % (N, L.min() * 100, L.max() * 100))
    return ob


def ribbons(curves_obj, head_centre, step=2, width_scale=2.2, rgb=(0.11, 0.065, 0.035)):
    """A mesh of flat ribbons for export (glTF has no curves): every `step`-th strand becomes a strip of two
    vertices per point, facing out from the head, `width_scale` times the strand width so the thinned set keeps its
    coverage. Returns a new mesh object in world space with a double-sided hair material."""
    cv = curves_obj.data
    mw = curves_obj.matrix_world
    n_pts = len(cv.points)
    pos = np.zeros(n_pts * 3, np.float32)
    cv.points.foreach_get("position", pos)
    pos = pos.reshape(-1, 3)
    rad = np.zeros(n_pts, np.float32)
    cv.attributes["radius"].data.foreach_get("value", rad)
    sizes = np.zeros(len(cv.curves), np.int32)
    cv.curves.foreach_get("points_length", sizes)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    M = np.array(mw)
    P = pos @ M[:3, :3].T + M[:3, 3]
    hc = np.array(head_centre[:])
    verts, faces = [], []
    for k in range(0, len(sizes), step):
        a, n = starts[k], sizes[k]
        pts = P[a:a + n]
        tang = np.gradient(pts, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        out = pts - hc
        side = np.cross(tang, out)
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
        w = rad[a:a + n, None] * width_scale * 2
        base = len(verts)
        for i in range(n):
            verts.append(pts[i] - side[i] * w[i])
            verts.append(pts[i] + side[i] * w[i])
        for i in range(n - 1):
            q = base + 2 * i
            faces.append((q, q + 1, q + 3, q + 2))
    me = bpy.data.meshes.new("hair_ribbons")
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.update()
    ob = bpy.data.objects.new("hair_ribbons", me)
    mat = bpy.data.materials.new("hair_ribbons")
    mat.use_nodes = True
    mat.use_backface_culling = False
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = 0.55
    me.materials.append(mat)
    return ob
