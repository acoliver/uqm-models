"""Build an animated comm-screen shot for one character from its model, anim.json and a voice line.

blender -b -P tools/comm_video.py -- <video.json> <out.blend> [preview_frames]

video.json:
  {"race": "spathi", "voice": "<ogg>", "plate": "<background png>", "profile": "wet|skin|fur|hard",
   (anim.json may add "material": {"alpha", "transmission", "roughness", "inner_glow"} for see-through bodies,
    or "material": {"crystal": {"chroma_min", "z_min", "z_max", "tint", "inner_glow"} | {"all": true}} for crystal)
   "instances": [{"model": "<glb>", "anim": "<anim.json>", "pos": [x, depth, z], "width": 1.0,
                  "yaw": 0, "speaker": true, "seed": 1}],
   "camera": {"fill": 0.8, "lens": 35, "elev": 0.08}}

anim.json gives positions in the model's normalized front view (see front_grid.py: x 0..1
left to right, z 0..1 bottom to top; sizes are fractions of the model's width):
  {"eyes": [{"name", "x", "z", "r", "ry"?, "lid_rgb"?: [r, g, b]}],
   "blink": "independent" | "together" | "none",
   "mouth": {"x", "z", "w", "h"} | null,
   "talk": ["mouth", "glow", "body", "parts"]     (how speech shows; any combination),
   "parts": [{"name", "anchor": [x, z], "tip": [x, z], "r", "motion": "sway|wave|curl|pulse|bob",
              "amp": degrees (pulse: percent), "period_s", "slot": game ambient slot or null,
              "talk": bool}],
   "glows": [{"name", "x", "z", "r", "rgb": [r, g, b], "period_s", "talk": bool, "strength"?: emission scale (default 1)}],
   "idle": {"sway_deg": 1.5, "breath": 0.012}}

Each point is mapped onto the mesh by casting a ray from the front. Parts become bones whose
weights fall off around the anchor-tip segment; they move in bursts timed from the game's
ambient slot (game_anims.json next to anim.json), or continuously. Eyes get shader eyelids
that blink on the game's 1-4 s timers, the mouth a shape key and a darkening gap driven by the
voice's loudness, glows an emission pulse. The plate is a soft-focus backdrop.
If preview_frames is given (comma list), renders those frames next to out.blend and exits.
"""
import json
import math
import os
import sys

import aud
import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:]
SPEC = json.load(open(argv[0]))
OUT_BLEND = argv[1]
PREVIEW = [int(f) for f in argv[2].split(",")] if len(argv) > 2 else None
FPS = 24
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = FPS
PROFILE_SSS = {"wet": 0.10, "skin": 0.06, "fur": 0.02, "hard": 0.0}


# ---------------------------------------------------------------- helpers
def verts(obj):
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def import_glb(path, name, target_faces=70000):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    arms = [o for o in new if o.type == "ARMATURE"]  # a posed human keeps its own skeleton
    for o in new:
        if o.type not in ("MESH", "ARMATURE"):
            bpy.data.objects.remove(o)
    for o in meshes + arms:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    # join into the mesh that carries shape keys (a human body), so its keys survive
    keyed = [o for o in meshes if o.data.shape_keys]
    bpy.context.view_layer.objects.active = max(keyed, key=lambda o: len(o.data.shape_keys.key_blocks)) if keyed else meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    mesh = bpy.context.view_layer.objects.active
    mesh.name = name
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    ratio = target_faces / max(1, len(mesh.data.polygons))
    if ratio < 1 and not mesh.data.shape_keys:
        mod = mesh.modifiers.new("decimate", "DECIMATE")
        mod.ratio = ratio
        bpy.ops.object.modifier_apply(modifier=mod.name)
    for p in mesh.data.polygons:
        p.use_smooth = True
    mesh.select_set(False)
    mesh["import_arms"] = [a.name for a in arms]
    return mesh


def mnode(nt, op, a, b=None, clamp=False):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    for idx, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[idx].default_value = v
        else:
            nt.links.new(v, n.inputs[idx])
    return n.outputs[0]


def sock(sockets, name, kind="RGBA"):
    return next(s for s in sockets if s.name == name and s.type == kind)


def color_mix(nt, blend="MIX"):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "RGBA"
    n.blend_type = blend
    return n


def float_mix(nt, fac, a, b):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "FLOAT"
    for nm, v in (("Factor", fac), ("A", a), ("B", b)):
        s_ = sock(n.inputs, nm, "VALUE")
        if isinstance(v, (int, float)):
            s_.default_value = v
        else:
            nt.links.new(v, s_)
    return sock(n.outputs, "Result", "VALUE")


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def seg(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(1e-9, ab @ ab), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1), t


def noise(t, freq, seed):
    r = np.random.default_rng(seed)
    out = np.zeros_like(t)
    for k in range(3):
        f = freq * (1 + 0.7 * k) * r.uniform(0.8, 1.25)
        out += np.sin(2 * np.pi * f * t + r.uniform(0, 2 * np.pi)) / (k + 1)
    return out / 1.83


def blink_track(rng, duration, first=(0.3, 2.0), gap=(1.0, 4.0), double=0.15):
    keys, tb = [], rng.uniform(*first)
    while tb < duration + 1:
        for rep in range(2 if rng.random() < double else 1):
            t0 = tb + rep * 0.38
            keys += [(t0, 0.0), (t0 + 0.08, 1.0), (t0 + 0.15, 1.0), (t0 + 0.30, 0.0)]
        tb += rng.uniform(*gap)
    return keys


def blink_curve(keys, t):
    tk = np.array([k[0] for k in keys])
    vk = np.array([k[1] for k in keys])
    out = np.interp(t, tk, vk, left=0.0, right=0.0)
    return out * out * (3 - 2 * out)


def key_values(node, track, every=2):
    for i in range(0, len(track), every):
        node.outputs[0].default_value = float(track[i])
        node.outputs[0].keyframe_insert("default_value", frame=i + 1)


def crystal_facets(obj, mask, spec):
    """Give crystal faces hard planar shading (material.crystal "facets": number of prism sides). A generated crystal
    is a smooth, slightly lumpy surface, and smooth normals on clear glass read as jelly. Each crystal face's
    normal is snapped to the nearest of a few directions (the sides of an n-sided prism around the vertical, a
    pointed tip above at "tip_deg" elevation, the same below), written as custom split normals, so light breaks
    into flat facets with sharp edges between them. The geometry is unchanged."""
    me = obj.data
    nf = int(spec["facets"])
    tip = math.radians(spec.get("tip_deg", 50))
    side_max = math.radians(spec.get("side_deg", 28))
    off = math.radians(spec.get("facet_offset", 0))
    dirs = []
    for k in range(nf):
        a = off + 2 * math.pi * (k + 0.5) / nf
        dirs.append((math.cos(a), math.sin(a), 0.0))
        for el in (tip, -tip):
            dirs.append((math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)))
    dirs += [(0, 0, 1), (0, 0, -1)]
    D = np.array(dirs)
    D /= np.linalg.norm(D, axis=1)[:, None]
    fn = np.empty(len(me.polygons) * 3)
    me.polygons.foreach_get("normal", fn)
    fn = fn.reshape(-1, 3)
    fv = [p.vertices[:] for p in me.polygons]
    face_m = np.array([mask[list(v)].mean() for v in fv])
    el = np.degrees(np.arcsin(np.clip(fn[:, 2], -1, 1)))
    snap = D[np.argmax(fn @ D.T, axis=1)]
    # near-vertical faces only snap to the side planes, so a prism's sides do not pick up tip normals
    side = np.abs(np.radians(el)) < side_max
    if side.any():
        Ds = D[[3 * k for k in range(nf)]]
        snap[side] = Ds[np.argmax(fn[side] @ Ds.T, axis=1)]
    me.calc_normals_split() if hasattr(me, "calc_normals_split") else None
    ln = np.empty(len(me.loops) * 3)
    me.corner_normals.foreach_get("vector", ln)
    ln = ln.reshape(-1, 3)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", lt)
    tot = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", tot)
    hard = face_m > 0.5
    for f in np.where(hard)[0]:
        ln[lt[f]:lt[f] + tot[f]] = snap[f]
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.normals_split_custom_set(ln.tolist())
    print(f"  crystal facets: {int(hard.sum())} faces snapped to {len(D)} directions", flush=True)


def crystal_hulls(obj, mask, spec, V, img):
    """Replace lumpy generated crystals with clean cut ones (material.crystal "hulls": {"min_verts", "planar_deg",
    "tint"}). The crystal faces are split into separate crystals (connectivity of crystal vertices, welded by
    position because glTF splits vertices on UV seams); each crystal big enough becomes its convex hull with
    near-coplanar faces dissolved into flat facets, tinted from the mean texture colour of its own crystal (the
    Chmmr's aqua, lavender and rose crystals). Real crystals are convex prisms, so the hull keeps the shape and
    loses only the lumps that made the smooth glass read as jelly. Returns the new objects; the caller makes the
    old crystal surface invisible."""
    hs = spec["hulls"] if isinstance(spec["hulls"], dict) else {}
    me = obj.data
    n = len(V)
    # group crystal vertices by space, not mesh edges: the crystal mask has holes (white-painted patches), so edge
    # connectivity broke each crystal into fragments. Occupied voxels of "voxel" x width join their 26 neighbours;
    # separate crystals stand further apart than one voxel.
    m = mask > 0.5
    vs = hs.get("voxel", 0.015) * max(np.ptp(V[:, 0]), 1e-6)
    cell = np.floor(V / vs).astype(np.int64)
    occ = {}
    for i in np.where(m)[0]:
        occ.setdefault(tuple(cell[i]), len(occ))
    parent = np.arange(len(occ))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for c, ci in occ.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    cj = occ.get((c[0] + dx, c[1] + dy, c[2] + dz))
                    if cj is not None:
                        ra, rb = find(ci), find(cj)
                        if ra != rb:
                            parent[ra] = rb
    roots = np.array([find(occ[tuple(cell[i])]) if m[i] else -1 for i in range(n)])
    sp = hs.get("split")
    if sp:
        # one fused piece (the Probe: a ruby on top of a cluster of hanging crystals that touch where they hang):
        # above "z" is one gem; below, each crystal is seeded by its separate tip in the "seed_z" band (voxel groups
        # in plan view only) and every lower vertex joins the nearest seed in plan view
        zn_ = (V[:, 2] - V[:, 2].min()) / max(np.ptp(V[:, 2]), 1e-6)
        up = m & (zn_ >= sp["z"])
        low = m & (zn_ < sp["z"])
        roots = np.full(n, -1)
        roots[up] = 0
        # the hanging crystals are vertical prisms side by side, so they separate in plan view: k-means on the
        # plan-view positions of the lower part, k = "k" crystals (counted on the concept), farthest-point start
        li = np.where(low)[0]
        P2 = V[li, :2]
        k = int(sp.get("k", 6))
        if k == 0:  # only the top becomes a cut stone; the lower crystals keep their generated shape
            li = li[:0]
            P2 = P2[:0]
        cen = [P2[np.argmin(P2[:, 0])]] if k else []
        for _ in range(k - 1):
            d = np.min(((P2[:, None, :] - np.array(cen)[None]) ** 2).sum(-1), axis=1)
            cen.append(P2[np.argmax(d)])
        cen = np.array(cen)
        near = np.zeros(0, int)
        for _ in range(30 if k else 0):
            near = np.argmin(((P2[:, None, :] - cen[None]) ** 2).sum(-1), axis=1)
            cen = np.array([P2[near == c].mean(0) if (near == c).any() else cen[c] for c in range(k)])
        roots[li] = 1 + near
        ids = range(k)
        print(f"  crystal split: gem {int(up.sum())} vertices, {len(ids)} hanging crystals", flush=True)
    col = None
    if img is not None:
        W, H = img.size
        px = np.empty(W * H * 4, np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(H, W, 4)[..., :3]
        luv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", luv)
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        vu = np.zeros((n, 2))
        cnt = np.zeros(n)
        np.add.at(vu, lv, luv.reshape(-1, 2))
        np.add.at(cnt, lv, 1)
        vu /= np.maximum(cnt, 1)[:, None]
        col = px[np.clip((vu[:, 1] % 1) * (H - 1), 0, H - 1).astype(int),
                 np.clip((vu[:, 0] % 1) * (W - 1), 0, W - 1).astype(int)]
    u, cnt = np.unique(roots[roots >= 0], return_counts=True)
    print(f"  crystal pieces: {int(m.sum())} vertices, sizes {sorted(cnt.tolist(), reverse=True)[:10]}", flush=True)
    made, covered = [], np.zeros(n, bool)
    for r, k in zip(u, cnt):
        if k < hs.get("min_verts", 2500):
            continue
        sel = roots == r
        bm = bmesh.new()
        for p in V[sel]:
            bm.verts.new(p)
        res = bmesh.ops.convex_hull(bm, input=bm.verts[:])
        bmesh.ops.delete(bm, geom=list({g for g in res.get("geom_interior", []) + res.get("geom_unused", [])
                                        if isinstance(g, bmesh.types.BMVert)}), context="VERTS")
        bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(hs.get("planar_deg", 9)), verts=bm.verts[:],
                                 edges=bm.edges[:])
        hm = bpy.data.meshes.new(f"{obj.name}_crystal{len(made)}")
        bm.to_mesh(hm)
        bm.free()
        for poly in hm.polygons:
            poly.use_smooth = False
        ho = bpy.data.objects.new(hm.name, hm)
        bpy.context.scene.collection.objects.link(ho)
        ho.matrix_world = obj.matrix_world.copy()
        rgb = np.array(spec.get("rgb", [0.92, 0.92, 1.0]))
        cols = hs.get("colours")  # explicit tints by crystal centre x (front grid), nearest wins
        if cols:
            cx_ = (V[sel, 0].mean() - V[:, 0].min()) / max(np.ptp(V[:, 0]), 1e-6)
            cz_ = (V[sel, 2].mean() - V[:, 2].min()) / max(np.ptp(V[:, 2]), 1e-6)
            rgb = np.array(min(cols, key=lambda c: abs(c.get("x", cx_) - cx_) + abs(c.get("z", cz_) - cz_))["rgb"])
        elif col is not None:
            c = col[sel].mean(0)
            c = c / max(c.max(), 1e-3)
            rgb = (1 - hs.get("tint", 0.35)) * np.ones(3) + hs.get("tint", 0.35) * c
        hmat = bpy.data.materials.new(hm.name)
        hmat.use_nodes = True
        b = hmat.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*rgb, 1)
        b.inputs["Transmission Weight"].default_value = 1.0
        b.inputs["Roughness"].default_value = spec.get("roughness", 0.02)
        b.inputs["IOR"].default_value = spec.get("ior", 1.6)
        b.inputs["Specular IOR Level"].default_value = spec.get("specular", 0.6)
        b.inputs["Coat Weight"].default_value = spec.get("coat", 0.4)
        b.inputs["Coat Roughness"].default_value = 0.03
        b.inputs["Emission Color"].default_value = (*rgb, 1)
        b.inputs["Emission Strength"].default_value = spec.get("inner_glow", 0.08)
        if hs.get("depth_shade"):
            # deep colour where the stone faces the camera (light travels through the most stone), bright toward
            # the edges; with nothing bright to refract, a single base colour gave every facet the same flat red
            ntm = hmat.node_tree
            lw = ntm.nodes.new("ShaderNodeLayerWeight")
            lw.inputs["Blend"].default_value = 0.5
            ramp = ntm.nodes.new("ShaderNodeValToRGB")
            ramp.color_ramp.elements[0].color = (*(rgb * hs.get("deep", 0.35)), 1)
            ramp.color_ramp.elements[1].color = (*np.minimum(rgb * hs.get("edge", 1.6) + 0.08, 1.0), 1)
            ntm.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
            ntm.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
            ntm.links.new(ramp.outputs["Color"], b.inputs["Emission Color"])
        hmat.surface_render_method = "DITHERED"
        hmat.use_raytrace_refraction = True
        hmat.thickness_mode = "SPHERE"
        hm.materials.append(hmat)
        if hs.get("inner"):
            # a smaller copy turned half a facet inside the stone: its faces refract and reflect inside the first,
            # the internal facet sparkle a cut gem has (one clear surface alone reads as coloured plastic)
            inn = ho.copy()
            inn.data = hm.copy()
            c0 = np.array(V[sel].mean(0))
            bmi = bmesh.new()
            bmi.from_mesh(inn.data)
            rot = Matrix.Rotation(math.radians(hs.get("inner_turn", 22.5)), 4, "Z")
            sc = hs.get("inner_scale", 0.72)
            for v in bmi.verts:
                q = v.co - Vector(c0)
                v.co = Vector(c0) + (rot @ (q * sc))
            bmi.to_mesh(inn.data)
            bmi.free()
            bpy.context.scene.collection.objects.link(inn)
            made.append(inn)
        made.append(ho)
        covered |= sel
        print(f"  crystal hull {len(made) - 1}: {k} vertices -> {len(hm.polygons)} facets, tint {np.round(rgb, 2)}, "
              f"x {(V[sel, 0].mean() - V[:, 0].min()) / max(np.ptp(V[:, 0]), 1e-6):.2f} "
              f"z {(V[sel, 2].mean() - V[:, 2].min()) / max(np.ptp(V[:, 2]), 1e-6):.2f}",
              flush=True)
    return made, covered


def make_crystal(obj, m, bsdf, base, spec, V):
    """Blend a crystal shader into the regions of a generated mesh that are crystal (anim.json material.crystal).

    Generated models bake crystal and metal into one textured mesh, so the crystal regions are found per vertex from
    the texture colour under the vertex: tinted (chroma above chroma_min) and inside the z_min..z_max band of the
    model height; {"all": true} makes the whole body crystal. The crystal is a clear, glossy transmissive surface
    tinted by the texture, with a clear coat for sharp glints, EEVEE raytraced refraction through it, and a faint
    inner glow from the texture so it still reads against a dark background."""
    nt = m.node_tree
    n = len(obj.data.vertices)
    if spec.get("all"):
        mask = np.ones(n)
    else:
        img = base.node.image if base is not None and hasattr(base.node, "image") else None
        mask = np.zeros(n)
        if img is not None:
            W, H = img.size
            px = np.empty(W * H * 4, np.float32)
            img.pixels.foreach_get(px)
            px = px.reshape(H, W, 4)[..., :3]
            uv = obj.data.uv_layers.active.data
            loops = obj.data.loops
            luv = np.empty(len(loops) * 2, np.float32)
            uv.foreach_get("uv", luv)
            lv = np.empty(len(loops), np.int32)
            loops.foreach_get("vertex_index", lv)
            luv = luv.reshape(-1, 2)
            vu = np.zeros((n, 2))
            cnt = np.zeros(n)
            np.add.at(vu, lv, luv)
            np.add.at(cnt, lv, 1)
            vu /= np.maximum(cnt, 1)[:, None]
            xi = np.clip((vu[:, 0] % 1.0) * (W - 1), 0, W - 1).astype(int)
            yi = np.clip((vu[:, 1] % 1.0) * (H - 1), 0, H - 1).astype(int)
            col = px[yi, xi]
            chroma = col.max(1) - col.min(1)
            z = V[:, 2]
            zn = (z - z.min()) / max(np.ptp(z), 1e-6)
            # the texture paints crystal highlights white, and white has no chroma: "white_min" counts bright texels as
            # crystal too, otherwise those patches rendered as opaque white paint (the Chmmr's milky blotches)
            tinted = (chroma > spec.get("chroma_min", 0.05)) | (col.max(1) > spec.get("white_min", 9.0))
            mask = (tinted & (zn >= spec.get("z_min", 0.0)) & (zn <= spec.get("z_max", 1.0))).astype(float)
            # smooth the mask over the mesh so the boundary is a soft blend and stray texels do not speckle
            ed = np.empty(len(obj.data.edges) * 2, np.int32)
            obj.data.edges.foreach_get("vertices", ed)
            ed = ed.reshape(-1, 2)
            fill = spec.get("fill", 0)  # extra passes that also grow the mask, closing holes inside crystal faces
            for it in range(3 + fill):
                acc = mask.copy()
                deg = np.ones(n)
                np.add.at(acc, ed[:, 0], mask[ed[:, 1]])
                np.add.at(acc, ed[:, 1], mask[ed[:, 0]])
                np.add.at(deg, ed[:, 0], 1)
                np.add.at(deg, ed[:, 1], 1)
                mask = acc / deg
                if it < fill:
                    mask = np.clip(mask * 1.8, 0, 1)
            print(f"  crystal mask: {int((mask > 0.5).sum())} of {n} vertices", flush=True)
    if spec.get("smooth", 0) and not obj.data.shape_keys:
        # generated crystal faces are bumpy at the scale of a few texels, and a bumpy mirror spreads a sun's
        # highlight into a big ragged white patch (the Probe's table facet). Taubin smoothing (shrink then inflate)
        # removes the bumps but keeps the facets and the volume.
        co = np.empty(n * 3)
        obj.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        ed = np.empty(len(obj.data.edges) * 2, np.int32)
        obj.data.edges.foreach_get("vertices", ed)
        ed = ed.reshape(-1, 2)
        deg = np.zeros(n)
        np.add.at(deg, ed[:, 0], 1)
        np.add.at(deg, ed[:, 1], 1)
        w = np.clip(mask, 0, 1)[:, None]
        for _ in range(int(spec["smooth"])):
            for lam in (0.5, -0.53):
                acc = np.zeros_like(co)
                np.add.at(acc, ed[:, 0], co[ed[:, 1]])
                np.add.at(acc, ed[:, 1], co[ed[:, 0]])
                avg = acc / np.maximum(deg, 1)[:, None]
                co = co + lam * w * (avg - co)
        obj.data.vertices.foreach_set("co", co.ravel())
        obj.data.update()
    for ex in spec.get("exclude", []):
        # metal fittings inside the crystal area (the Chmmr's wand) stay metal: front-grid x and z boxes, optionally
        # limited to a depth band d (side grid units)
        xn = (V[:, 0] - V[:, 0].min()) / max(np.ptp(V[:, 0]), 1e-6)
        zn_ = (V[:, 2] - V[:, 2].min()) / max(np.ptp(V[:, 2]), 1e-6)
        dn = (V[:, 1] - V[:, 1].min()) / max(np.ptp(V[:, 0]), 1e-6)
        inb = (xn >= ex["x"][0]) & (xn <= ex["x"][1]) & (zn_ >= ex["z"][0]) & (zn_ <= ex["z"][1])
        if "d" in ex:
            inb &= (dn >= ex["d"][0]) & (dn <= ex["d"][1])
        mask[inb] = 0.0
        print(f"  crystal exclude: {int(inb.sum())} vertices", flush=True)
    hull_objs = []
    if spec.get("hulls"):
        img_ = base.node.image if base is not None and hasattr(base.node, "image") else None
        # crystals join each other through the base ring, so they are split above "z_min" of the hulls
        zn_h = (V[:, 2] - V[:, 2].min()) / max(np.ptp(V[:, 2]), 1e-6)
        hz = spec["hulls"].get("z_min", 0.0) if isinstance(spec["hulls"], dict) else 0.0
        hull_objs, covered = crystal_hulls(obj, mask * (zn_h >= hz), spec, V, img_)
        obj["crystal_hulls"] = [h.name for h in hull_objs]
        # the old surface inside the new crystals turns invisible; crystal bits too small for a hull stay as before
        cov = obj.data.attributes.new("crystal_gone", "FLOAT", "POINT")
        cov.data.foreach_set("value", covered.astype(np.float32))
    if spec.get("facets"):
        crystal_facets(obj, mask, spec)
    attr = obj.data.attributes.get("crystal") or obj.data.attributes.new("crystal", "FLOAT", "POINT")
    attr.data.foreach_set("value", mask.astype(np.float32))
    print(f"crystal: {int((mask > 0.5).sum())} of {n} vertices", flush=True)
    out = next(nd for nd in nt.nodes if nd.type == "OUTPUT_MATERIAL")
    old_shader = out.inputs["Surface"].links[0].from_socket
    cr = nt.nodes.new("ShaderNodeBsdfPrincipled")
    cr.name = "crystal_bsdf"  # the glow pass below adds its emission here too
    rc = spec.get("recolour")
    if base is not None and rc:
        # the generated texture can carry details the art does not have (the Probe's frosted grey table facet,
        # which read as a white disc through clear crystal); above z_min the crystal takes one set colour instead
        z = V[:, 2]
        zn = (z - z.min()) / max(np.ptp(z), 1e-6)
        w = np.clip((zn - rc["z_min"]) / max(rc.get("blend", 0.04), 1e-3), 0, 1)
        ra = obj.data.attributes.get("crystal_rc") or obj.data.attributes.new("crystal_rc", "FLOAT", "POINT")
        ra.data.foreach_set("value", w.astype(np.float32))
        an = nt.nodes.new("ShaderNodeAttribute")
        an.attribute_name = "crystal_rc"
        rmix = nt.nodes.new("ShaderNodeMix")
        rmix.data_type = "RGBA"
        nt.links.new(an.outputs["Fac"], rmix.inputs["Factor"])
        nt.links.new(base, rmix.inputs["A"])
        rmix.inputs["B"].default_value = (*rc["rgb"], 1)
        base = rmix.outputs["Result"]
    if spec.get("rgb"):
        # one even tint: the generated texture paints highlights and cloudy blotches into the crystal, and used as the
        # colour they made the Chmmr read as milk glass. Clear crystal gets its detail from facets and refraction.
        cr.inputs["Base Color"].default_value = (*spec["rgb"], 1)
        cr.inputs["Emission Color"].default_value = (*spec.get("glow_rgb", spec["rgb"]), 1)
    elif base is not None:
        tint = nt.nodes.new("ShaderNodeMix")
        tint.data_type = "RGBA"
        tint.inputs["Factor"].default_value = 1.0 - spec.get("tint", 0.6)
        nt.links.new(base, tint.inputs["A"])
        tint.inputs["B"].default_value = (1, 1, 1, 1)
        nt.links.new(tint.outputs["Result"], cr.inputs["Base Color"])
        nt.links.new(base, cr.inputs["Emission Color"])
    cr.inputs["Transmission Weight"].default_value = spec.get("transmission", 1.0)
    cr.inputs["Roughness"].default_value = spec.get("roughness", 0.03)
    cr.inputs["IOR"].default_value = spec.get("ior", 1.55)
    # flat facets that face the camera mirror the key light (which sits near the camera); weaker specular keeps that
    # a glint instead of a white disc
    cr.inputs["Specular IOR Level"].default_value = spec.get("specular", 0.5)
    # a soft, light coat: a sharp strong coat turned the Probe's flat table facet into a white mirror of the key light
    cr.inputs["Coat Weight"].default_value = spec.get("coat", 0.25)
    cr.inputs["Coat Roughness"].default_value = 0.08
    cr.inputs["Emission Strength"].default_value = spec.get("inner_glow", 0.15)
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "crystal"
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(at.outputs["Fac"], mix.inputs["Fac"])
    nt.links.new(old_shader, mix.inputs[1])
    nt.links.new(cr.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    if hull_objs:
        ga = nt.nodes.new("ShaderNodeAttribute")
        ga.attribute_name = "crystal_gone"
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        gm = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(ga.outputs["Fac"], gm.inputs["Fac"])
        nt.links.new(mix.outputs["Shader"], gm.inputs[1])
        nt.links.new(tr.outputs["BSDF"], gm.inputs[2])
        nt.links.new(gm.outputs["Shader"], out.inputs["Surface"])
        mix = gm
    if spec.get("edge_glow"):
        # real crystal flashes bright along its edges and at grazing angles (total internal reflection); with no
        # bright environment to reflect, EEVEE glass reads as a flat grey slab. A faint emission that rises toward
        # grazing angles, only on crystal, brings back the edges.
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = spec.get("edge_blend", 0.35)
        pw = nt.nodes.new("ShaderNodeMath")
        pw.operation = "POWER"
        nt.links.new(lw.outputs["Facing"], pw.inputs[0])
        pw.inputs[1].default_value = spec.get("edge_power", 2.0)
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        nt.links.new(pw.outputs["Value"], mul.inputs[0])
        nt.links.new(at.outputs["Fac"], mul.inputs[1])
        mul2 = nt.nodes.new("ShaderNodeMath")
        mul2.operation = "MULTIPLY"
        nt.links.new(mul.outputs["Value"], mul2.inputs[0])
        mul2.inputs[1].default_value = spec["edge_glow"]
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*spec.get("edge_rgb", spec.get("rgb", [0.9, 0.9, 1.0])), 1)
        nt.links.new(mul2.outputs["Value"], em.inputs["Strength"])
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(mix.outputs["Shader"], add.inputs[0])
        nt.links.new(em.outputs["Emission"], add.inputs[1])
        nt.links.new(add.outputs["Shader"], out.inputs["Surface"])
    m.surface_render_method = "DITHERED"
    m.use_raytrace_refraction = spec.get("raytrace", True)
    m.thickness_mode = spec.get("thickness", "SPHERE")
    bpy.context.scene.eevee.use_raytracing = True


def reshape(obj, bands):
    """Widen or slim a generated model by height (anim.json "reshape": [[z, sx, sy], ...], z in 0..1 of the height,
    scales interpolated between bands). The Kohr-Ah needed a 50% wider head and a body twice as wide; regenerating
    the shape would cost an hour and lose a model the user liked. Shape keys are not touched (generic models have none)."""
    me = obj.data
    V = verts(obj)
    z = (V[:, 2] - V[:, 2].min()) / max(np.ptp(V[:, 2]), 1e-6)
    b = np.array(bands, float)
    sx = np.interp(z, b[:, 0], b[:, 1])
    sy = np.interp(z, b[:, 0], b[:, 2])
    w0 = np.ptp(V[:, 0])
    cx = (V[:, 0].min() + V[:, 0].max()) / 2
    cy = np.median(V[:, 1])
    V[:, 0] = cx + (V[:, 0] - cx) * sx
    V[:, 1] = cy + (V[:, 1] - cy) * sy
    me.vertices.foreach_set("co", V.ravel())
    me.update()
    print(f"reshape: overall width x{np.ptp(V[:, 0]) / max(1e-6, w0):.2f}", flush=True)


def add_hangers(arm, obj, A, point, Wd, Ht, k):
    """Chains from overhead to cuffs on the body (anim.json "hangers": [{"at": [x, z] front-grid point on the body,
    "bone": "root" or a part bone like "p0" (default root), "cuff_r": cuff radius / width, "length": chain length /
    height, "link": link length / width, "spread": [dx, dz] lean of the chain top / width}]).
    The Druuge hangs by arm cuffs above his elbows; without chains he floated, grasping at air. Each chain is a row of
    torus links built at rest, parented to the bone it holds, so the body and chains always meet when he sways; the top
    is out of frame above."""
    mat = bpy.data.materials.new(f"chain{k}")
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*A.get("chain_rgb", [0.42, 0.38, 0.32]), 1)
    b.inputs["Metallic"].default_value = 1.0
    b.inputs["Roughness"].default_value = 0.38
    made = 0
    for h in A.get("hangers", []):
        p = Vector(point(*h["at"]))
        cr = h.get("cuff_r", 0.05) * Wd
        link = h.get("link", 0.035) * Wd
        top = p + Vector((h.get("spread", [0, 0])[0] * Wd, h.get("spread", [0, 0])[1] * Wd, h.get("length", 1.5) * Ht))
        bone = h.get("bone", "root")
        objs = []
        # cuff: a thick ring around the limb, axis along the limb (given by "axis" or vertical)
        bpy.ops.mesh.primitive_torus_add(major_radius=cr, minor_radius=cr * 0.28, major_segments=32, minor_segments=10,
                                         location=p)
        cuff = bpy.context.active_object
        ax = Vector(h.get("axis", [0, 0, 1])).normalized()
        cuff.rotation_mode = "QUATERNION"
        cuff.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(ax)
        cuff.scale = (1.0, 1.0, 1.6)
        objs.append(cuff)
        d = top - (p + Vector((0, 0, cr * 0.9)))
        n = max(2, int(d.length / (link * 0.78)))
        dirn = d.normalized()
        rq = Vector((0, 0, 1)).rotation_difference(dirn)
        start = p + Vector((0, 0, cr * 0.9))
        for i in range(n):
            c = start + d * ((i + 0.5) / n)
            bpy.ops.mesh.primitive_torus_add(major_radius=link * 0.5, minor_radius=link * 0.11, major_segments=16,
                                             minor_segments=6, location=c)
            lk = bpy.context.active_object
            lk.rotation_mode = "QUATERNION"
            # stretch along the chain and alternate the link plane by 90 degrees, like real chain
            twist = Quaternion(dirn, math.pi / 2 * (i % 2))
            lk.rotation_quaternion = twist @ rq @ Quaternion((1, 0, 0), math.pi / 2)
            lk.scale = (1.0, 1.55, 1.0)
            objs.append(lk)
        for o in objs:
            o.data.materials.append(mat)
            for poly in o.data.polygons:
                poly.use_smooth = True
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.object.join()
        ch = bpy.context.active_object
        ch.name = f"chain{k}_{made}"
        mw = ch.matrix_world.copy()
        ch.parent = arm
        ch.parent_type = "BONE"
        ch.parent_bone = bone
        ch.matrix_world = mw
        made += 1
    if made:
        print(f"  hangers: {made} chains", flush=True)


def cover_patches(obj, nt, base, covers, V):
    """Paint over features the texture generator invented (anim.json "cover": [{"x", "z", "rx", "rz"} front-grid
    ellipses]): the Melnorme's texture had extra mouths with teeth on its side lobes. Each covered vertex takes the
    mean texture colour of the vertices in a ring just outside its ellipse, blended in with a soft edge; the surface
    normal detail stays, so the patch still reads as skin."""
    # base may already be the eyelid mix; the colour texture is the tree's image node
    img = next((nd.image for nd in nt.nodes if nd.type == "TEX_IMAGE" and nd.image is not None
                and nd.image.colorspace_settings.name == "sRGB"), None)
    if img is None:
        return base
    n = len(V)
    W, H = img.size
    px = np.empty(W * H * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(H, W, 4)[..., :3]
    loops = obj.data.loops
    luv = np.empty(len(loops) * 2, np.float32)
    obj.data.uv_layers.active.data.foreach_get("uv", luv)
    lv = np.empty(len(loops), np.int32)
    loops.foreach_get("vertex_index", lv)
    vu = np.zeros((n, 2))
    cnt = np.zeros(n)
    np.add.at(vu, lv, luv.reshape(-1, 2))
    np.add.at(cnt, lv, 1)
    vu /= np.maximum(cnt, 1)[:, None]
    col = px[np.clip((vu[:, 1] % 1) * (H - 1), 0, H - 1).astype(int), np.clip((vu[:, 0] % 1) * (W - 1), 0, W - 1).astype(int)]
    Wd = np.ptp(V[:, 0])
    xn = (V[:, 0] - V[:, 0].min()) / Wd
    zn = (V[:, 2] - V[:, 2].min()) / np.ptp(V[:, 2])
    front = V[:, 1] < np.percentile(V[:, 1], 70)
    fac = np.zeros(n)
    rgb = np.zeros((n, 3))
    for c in covers:
        d = np.sqrt(((xn - c["x"]) / c["rx"]) ** 2 + ((zn - c["z"]) / c["rz"]) ** 2)
        ring = (d > 1.15) & (d < 1.8) & front
        mean = col[ring].mean(0) if ring.any() else col.mean(0)
        if "rgb" in c:  # a given colour instead of the surroundings (the Zoq's slit eye, its periwinkle pod)
            mean = np.array(c["rgb"], float)
        f = np.clip((1.25 - d) / 0.35, 0, 1) * front * c.get("amount", 1.0)
        take = f > fac
        fac[take] = f[take]
        rgb[take] = mean
        print(f"  cover at ({c['x']}, {c['z']}): {int((f > 0.5).sum())} vertices, colour {np.round(mean, 3)}", flush=True)
    a = obj.data.attributes.new("cover_rgb", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", np.hstack([rgb, np.ones((n, 1))]).astype(np.float32).ravel())
    b = obj.data.attributes.new("cover_fac", "FLOAT", "POINT")
    b.data.foreach_set("value", fac.astype(np.float32))
    ca = nt.nodes.new("ShaderNodeAttribute")
    ca.attribute_type, ca.attribute_name = "GEOMETRY", "cover_rgb"
    fa = nt.nodes.new("ShaderNodeAttribute")
    fa.attribute_type, fa.attribute_name = "GEOMETRY", "cover_fac"
    mx = color_mix(nt)
    nt.links.new(fa.outputs["Fac"], sock(mx.inputs, "Factor", "VALUE"))
    nt.links.new(base, sock(mx.inputs, "A"))
    nt.links.new(ca.outputs["Color"], sock(mx.inputs, "B"))
    return sock(mx.outputs, "Result")


def simple_mat(name, rgb, rough=0.4, metal=0.0, emit=None, strength=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = strength
    return m


def smooth_obj(o, m):
    for poly in o.data.polygons:
        poly.use_smooth = True
    o.data.materials.append(m)
    return o


def table_cutouts(objs, chars, cut, tz):
    """Cut a round notch into the table top for each listed instance, so a character stands inside the table
    instead of growing out of it (the Spathi Safe Ones each stand in their own cut-out in the original)."""
    for k, rad in cut.items():
        arm, obj, Wd, Ht = chars[int(k)]
        p = arm.location
        bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=rad * Wd, depth=4 * Ht, location=(p.x, p.y, tz))
        cutter = bpy.context.active_object
        for o in objs:
            m = o.modifiers.new(f"cut{k}", "BOOLEAN")
            m.operation, m.object, m.solver = "DIFFERENCE", cutter, "EXACT"
        cutter.hide_render = True
        cutter.hide_viewport = True


def table_items(items, centre, tw, td, tz):
    """Things lying on the table ("items": [{"type": lamp|book|dish|pen|ball, "at": [u, v] across and into the table
    from -0.5 to 0.5, "size": fraction of the table width, "rot": degrees, "rgb"}]). The Safe Ones' table has a lamp
    with a glowing orb, notebooks, dishes, a pen and a silver ball on it."""
    cxw, cyw = centre
    for j, it in enumerate(items):
        x = cxw + it["at"][0] * tw
        y = cyw + it["at"][1] * td
        sz = it.get("size", 0.06) * tw
        rot = math.radians(it.get("rot", 0))
        rgb = it.get("rgb")
        t = it["type"]
        made = []
        if t == "book":
            bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, tz + 0.09 * sz))
            o = bpy.context.active_object
            o.scale = (sz, 0.72 * sz, 0.18 * sz)
            made.append(smooth_obj(o, simple_mat(f"book{j}", rgb or (0.6, 0.04, 0.03), 0.6)))
            bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, tz + 0.185 * sz))
            o = bpy.context.active_object
            o.scale = (0.94 * sz, 0.66 * sz, 0.02 * sz)
            made.append(smooth_obj(o, simple_mat(f"pages{j}", (0.85, 0.83, 0.78), 0.8)))
        elif t == "dish":
            bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=sz / 2, depth=0.08 * sz, location=(x, y, tz + 0.04 * sz))
            made.append(smooth_obj(bpy.context.active_object, simple_mat(f"dish{j}", rgb or (0.55, 0.06, 0.04), 0.35)))
            for q in range(7):
                a = q * 2.4
                bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=6, radius=0.06 * sz,
                                                     location=(x + 0.22 * sz * math.cos(a), y + 0.22 * sz * math.sin(a),
                                                               tz + 0.1 * sz))
                made.append(smooth_obj(bpy.context.active_object, simple_mat(f"food{j}_{q}", (0.9, 0.6, 0.15), 0.5)))
        elif t == "pen":
            bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.035 * sz, depth=sz, location=(x, y, tz + 0.035 * sz))
            o = bpy.context.active_object
            o.rotation_euler = (0, math.pi / 2, 0)
            made.append(smooth_obj(o, simple_mat(f"pen{j}", rgb or (0.85, 0.55, 0.1), 0.3, 0.6)))
        elif t == "ball":
            bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=sz / 2, location=(x, y, tz + sz / 2))
            made.append(smooth_obj(bpy.context.active_object, simple_mat(f"ball{j}", rgb or (0.8, 0.82, 0.85), 0.25, 0.5)))
        elif t == "lamp":
            bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=0.45 * sz, radius2=0.08 * sz, depth=0.25 * sz,
                                            location=(x, y, tz + 0.125 * sz))
            made.append(smooth_obj(bpy.context.active_object, simple_mat(f"lampbase{j}", (0.65, 0.03, 0.03), 0.3)))
            bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.04 * sz, depth=1.6 * sz, location=(x, y, tz + 1.0 * sz))
            made.append(smooth_obj(bpy.context.active_object, simple_mat(f"lampstem{j}", (0.65, 0.03, 0.03), 0.3)))
            bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.3 * sz,
                                                 location=(x, y, tz + 1.95 * sz))
            made.append(smooth_obj(bpy.context.active_object,
                                   simple_mat(f"lamporb{j}", (1.0, 0.8, 0.3), 0.3, emit=(1.0, 0.75, 0.25), strength=6.0)))
        for o in made:
            # turn each item about its own centre
            o.location = Vector((x, y, o.location.z)) + Matrix.Rotation(rot, 3, "Z") @ (o.location - Vector((x, y, o.location.z)))
            o.rotation_euler.z += rot
            o.visible_shadow = True


def add_hat(arm, Wd, Ht, h, k):
    """A hat on a character's head ("hat" on a scene instance: {"type": "saucer" | "cone", "z": top of the head as a
    fraction of the height, "x": offset / width, "r": radius / width, "rgb", "beads": bool, "mobile": bool}),
    parented to the root bone so it moves with the body. The three Safe Ones wear different hats in the original."""
    p = arm.matrix_world @ Vector((h.get("x", 0.0) * Wd, h.get("y", 0.0) * Wd, h.get("z", 1.0) * Ht))
    r = h.get("r", 0.3) * Wd
    made = []
    if h["type"] == "saucer":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=16, radius=r, location=p + Vector((0, 0, 0.06 * r)))
        o = bpy.context.active_object
        o.scale = (1, 1, 0.12)
        made.append(smooth_obj(o, simple_mat(f"hat{k}", h.get("rgb", (0.86, 0.88, 0.9)), 0.25, 0.3)))
        if h.get("beads"):
            for q in range(26):
                a = 2 * math.pi * q / 26
                bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=6, radius=0.06 * r,
                                                     location=p + Vector((0.96 * r * math.cos(a), 0.96 * r * math.sin(a),
                                                                          -0.04 * r)))
                made.append(smooth_obj(bpy.context.active_object, simple_mat(f"bead{k}_{q}", (0.95, 0.45, 0.05), 0.3)))
    else:
        hh = h.get("height", 1.6) * r
        bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=r, radius2=0.08 * r, depth=hh, location=p + Vector((0, 0, hh / 2)))
        made.append(smooth_obj(bpy.context.active_object, simple_mat(f"hat{k}", h.get("rgb", (0.7, 0.05, 0.03)), 0.4)))
        bpy.ops.mesh.primitive_torus_add(major_radius=r, minor_radius=0.08 * r, location=p + Vector((0, 0, 0.03 * r)))
        made.append(smooth_obj(bpy.context.active_object, simple_mat(f"hatband{k}", (0.9, 0.85, 0.75), 0.4)))
        if h.get("mobile"):
            top = p + Vector((0, 0, hh))
            bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.025 * r, depth=0.9 * r, location=top + Vector((0, 0, 0.45 * r)))
            made.append(smooth_obj(bpy.context.active_object, simple_mat(f"wire{k}", (0.2, 0.2, 0.2), 0.4, 1.0)))
            for q, col in enumerate([(0.9, 0.2, 0.1), (0.1, 0.6, 0.9), (0.95, 0.75, 0.1), (0.2, 0.8, 0.3)]):
                a = 2 * math.pi * q / 4
                end = top + Vector((0.6 * r * math.cos(a), 0.6 * r * math.sin(a), 0.75 * r))
                mid = (top + Vector((0, 0, 0.9 * r)) + end) / 2
                d = end - (top + Vector((0, 0, 0.9 * r)))
                bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.015 * r, depth=d.length, location=mid)
                w = bpy.context.active_object
                w.rotation_mode = "QUATERNION"
                w.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d)
                made.append(smooth_obj(w, simple_mat(f"wire{k}_{q}", (0.2, 0.2, 0.2), 0.4, 1.0)))
                bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.1 * r, location=end - Vector((0, 0, 0.12 * r)))
                made.append(smooth_obj(bpy.context.active_object, simple_mat(f"mob{k}_{q}", col, 0.3)))
    bpy.context.view_layer.update()  # matrix_world lags behind scale/rotation edits until the depsgraph updates
    for o in made:
        mw = o.matrix_world.copy()
        o.parent = arm
        o.parent_type = "BONE"
        o.parent_bone = "root"
        o.matrix_world = mw
    print(f"  hat {h['type']} on instance {k}", flush=True)


def carve_mouth(obj, J):
    """Cut a real mouth into a generated mesh (anim.json "jaw").

    The image-to-3D shell has no mouth, so speech used to be faked by darkening the texture and pushing the lips with a
    shape key; teeth smeared and the mouth read as a blur. Here the front-surface faces inside a thin slit along the lip
    line are deleted, and a dark mouth bag (a pouch whose rim sits just behind the slit) is added to the same mesh. The
    lower jaw is then free to hinge open (the jaw bone in build_generic), taking the lower lip, lower teeth and the
    lower half of the bag with it. A Boolean cut removed only 10 faces: glTF splits vertices on UV seams, so the mesh is
    not closed and the exact solver cannot cut it.

    J: {"line": [[x, z] left corner, [x, z] middle, [x, z] right corner] in front-grid units, "slit": slit height,
        "cavity": cavity height and "depth": cavity depth (fractions of model width)}."""
    me = obj.data
    V = verts(obj)
    xmin, Wd, Ht, ymin = V[:, 0].min(), np.ptp(V[:, 0]), np.ptp(V[:, 2]), V[:, 1].min()
    faces = [tuple(p.vertices) for p in me.polygons]
    bvh = BVHTree.FromPolygons([tuple(v) for v in V], faces)
    (lx, lz), (mx, mz), (rx, rz) = J["line"]
    qa, qb, qc = np.linalg.solve(np.array([[lx * lx, lx, 1], [mx * mx, mx, 1], [rx * rx, rx, 1]]), [lz, mz, rz])
    slit, cav, depth = J.get("slit", 0.006) * Wd, J.get("cavity", 0.05) * Wd, J.get("depth", 0.1) * Wd

    def taper(x):
        u = np.clip(np.abs((x - (lx + rx) / 2) / ((rx - lx) / 2)), 0, 1)
        return np.maximum(0.08, 1 - u ** 2)

    n = 32
    xs = np.linspace(lx, rx, n)
    yf = np.empty(n)
    for i, x in enumerate(xs):
        z = qa * x * x + qb * x + qc
        hit = bvh.ray_cast(Vector((xmin + x * Wd, ymin - 1.0, z * Ht)), Vector((0, 1, 0)))
        yf[i] = hit[0].y if hit[0] is not None else ymin
    # delete front faces inside the slit
    C = np.array([p.center[:] for p in me.polygons])
    cx = (C[:, 0] - xmin) / Wd
    lz_ = (qa * cx * cx + qb * cx + qc) * Ht
    yfc = np.interp(cx, xs, yf)
    kill = ((cx > lx) & (cx < rx) & (np.abs(C[:, 2] - lz_) < slit / 2 * taper(cx))
            & (C[:, 1] < yfc + 0.025 * Wd))
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.where(kill)[0]], context="FACES")
    # the deleted faces leave a saw-tooth rim (the Arilou's smooth lips looked jagged): move the rim vertices onto the
    # smooth lip curve, upper rim to line + slit/2, lower rim to line - slit/2, both tapering to the corners
    snapped = 0
    if J.get("snap_edge", False):
        for v in bm.verts:
            if not any(e.is_boundary for e in v.link_edges):
                continue
            x = (v.co.x - xmin) / Wd
            if not (lx < x < rx):
                continue
            zl = (qa * x * x + qb * x + qc) * Ht
            h = slit / 2 * taper(x)
            if abs(v.co.z - zl) < max(2.5 * h, 0.012 * Wd) and v.co.y < np.interp(x, xs, yf) + 0.03 * Wd:
                v.co.z = zl + h if v.co.z >= zl else zl - h
                snapped += 1
    # the mouth bag: rings of (top rim, top back, bottom back, bottom rim), open at the front
    inside = bpy.data.materials.new("mouth_inside")
    inside.use_nodes = True
    ib = inside.node_tree.nodes["Principled BSDF"]
    ib.inputs["Base Color"].default_value = (*J.get("inside_rgb", [0.025, 0.005, 0.006]), 1)
    ib.inputs["Roughness"].default_value = 0.55  # wet but not lacquered: at 0.3 it read as glossy red plastic
    me.materials.append(inside)
    mi = len(me.materials) - 1
    rings = []
    for i, x in enumerate(xs):
        X, Z, t_ = xmin + x * Wd, (qa * x * x + qb * x + qc) * Ht, taper(x)
        y0 = yf[i] + 0.004 * Wd
        y1 = yf[i] + depth * t_
        rings.append([bm.verts.new((X, y0, Z + slit / 2 * t_)), bm.verts.new((X, y1, Z + cav / 2 * t_)),
                      bm.verts.new((X, y1, Z - cav / 2 * t_)), bm.verts.new((X, y0, Z - slit / 2 * t_))])
    new_faces = []
    for i in range(n - 1):
        for a_ in range(3):
            new_faces.append(bm.faces.new((rings[i][a_], rings[i + 1][a_], rings[i + 1][a_ + 1], rings[i][a_ + 1])))
    new_faces.append(bm.faces.new(rings[0]))
    new_faces.append(bm.faces.new(rings[-1][::-1]))
    for f in new_faces:
        f.material_index = mi
        f.smooth = True
    # normals face into the cavity, toward a viewer looking through the slit: the back wall must face -y
    bmesh.ops.recalc_face_normals(bm, faces=new_faces)
    if sum(new_faces[3 * i + 1].normal.y for i in range(n - 1)) > 0:
        bmesh.ops.reverse_faces(bm, faces=new_faces)
    bm.to_mesh(me)
    bm.free()
    me.update()
    print(f"carved mouth: removed {int(kill.sum())} faces, {snapped} rim vertices snapped to the lip curve, bag {len(new_faces)} faces", flush=True)
    return {"z_of_x": (qa, qb, qc), "x0": lx, "x1": rx, "xmin": xmin, "Wd": Wd, "Ht": Ht}


def bursts(slot, n, seed):
    """Activity 0.25..1 following a game ambient slot: plays for frames*rate ticks, then waits restart ticks."""
    if not slot:
        return np.ones(n)
    r = np.random.default_rng(seed)
    play = max(0.4, slot["frames"] * (slot["frame_ticks"][0] + slot["frame_ticks"][1] / 2) / 840)
    if "yoyo" in slot.get("flag_names", []):
        play *= 2
    q0, q1 = slot["restart_ticks"]
    a = np.zeros(n)
    t = r.uniform(0, 1.5)
    while t * FPS < n:
        s, e = int(t * FPS), int((t + play) * FPS)
        a[s:e] = 1
        t += play + (q0 + r.uniform(0, q1)) / 840 + 0.05
    k = np.hanning(9)
    a = np.convolve(a, k / k.sum(), mode="same")
    return 0.25 + 0.75 * a


# ---------------------------------------------------------------- audio
line = SPEC.get("voice")
snd = aud.Sound(line)
rate = snd.specs[0]
samples = snd.data()[:, 0].astype(np.float64)
duration = len(samples) / rate
n_frames = int(math.ceil(duration * FPS)) + FPS
hop = rate / FPS
env = np.array([np.sqrt(np.mean(samples[int(i * hop):int((i + 1) * hop)] ** 2)) if int(i * hop) < len(samples) else 0.0
                for i in range(n_frames)])
env = np.clip(env / max(1e-6, np.percentile(env[env > 0], 95)), 0, 1.3)
sm = np.zeros_like(env)
for i in range(1, len(env)):
    sm[i] = sm[i - 1] + (0.65 if env[i] > sm[i - 1] else 0.25) * (env[i] - sm[i - 1])
slow = np.convolve(sm, np.ones(18) / 18, mode="same")
t = np.arange(n_frames) / FPS
scene.frame_start, scene.frame_end = 1, n_frames


def burst_track(spec, seed=11):
    """Occasional shared flare-ups (camera "bursts": {"every": [min_s, max_s], "length": s}): glows with "burst": true
    and plate pulses with "burst": true all flare together (the Arilou's eyes, orb and red planet)."""
    if not spec:
        return np.zeros(n_frames)
    r = np.random.default_rng(seed)
    e0, e1 = spec.get("every", [3.0, 6.0])
    ln = spec.get("length", 1.2)
    a = np.zeros(n_frames)
    tt = spec.get("first", r.uniform(0.8, 2.0))
    while tt * FPS < n_frames:
        s_, e_ = int(tt * FPS), int((tt + ln) * FPS)
        a[s_:e_] = 1.0
        tt += ln + r.uniform(e0, e1)
    k = np.hanning(int(0.5 * FPS) * 2 + 1)
    return np.clip(np.convolve(a, k / k.sum(), mode="same"), 0, 1)


BURST = burst_track(SPEC.get("camera", {}).get("bursts"))


def follow(x, up=0.6, down=0.3):
    y = np.zeros_like(x)
    for i in range(1, len(x)):
        y[i] = y[i - 1] + (up if x[i] > y[i - 1] else down) * (x[i] - y[i - 1])
    return y


# Per-frame voice features for viseme lip sync: spectral centroid (bright "ee/eh" vs dark
# "oo/oh" vowels), high-band share (sibilants "s/sh"), and short dips in loudness inside
# speech (lip closures for "p/b/m").
_win = np.hanning(512)
_fr = np.fft.rfftfreq(512, 1 / rate)
_band = (_fr > 250) & (_fr < 4000)
cent = np.zeros(n_frames)
sib = np.zeros(n_frames)
for i in range(n_frames):
    seg_ = samples[int(i * hop):int(i * hop) + 512]
    if len(seg_) < 512:
        continue
    mag = np.abs(np.fft.rfft(seg_ * _win))
    cent[i] = (_fr[_band] * mag[_band]).sum() / max(mag[_band].sum(), 1e-9)
    sib[i] = mag[_fr > 4000].sum() / max(mag[_fr > 200].sum(), 1e-9)
voiced = env > 0.12
if voiced.any():
    med = np.median(cent[voiced])
    spread = max(np.subtract(*np.percentile(cent[voiced], [75, 25])), 1.0)
    zc = np.where(voiced, (cent - med) / spread, 0.0)
    sib_n = np.clip((sib - np.percentile(sib[voiced], 70)) / max(np.percentile(sib[voiced], 95), 1e-6), 0, 1)
else:
    zc = np.zeros(n_frames)
    sib_n = np.zeros(n_frames)
local_max = np.maximum.reduce([np.roll(sm, k) for k in range(-3, 4)])
closure = np.clip((local_max - sm) / np.maximum(local_max, 1e-6) - 0.45, 0, 1) * (local_max > 0.3)
VISEMES = {
    "aa_ah_ax_01": follow(np.clip(sm * (1 - np.abs(zc) / 2), 0, 1)),
    "ey_eh_uh_04": follow(np.clip(zc, 0, 1.5) / 1.5 * sm),
    "y_iy_ih_ix_06": follow(np.clip(zc - 0.8, 0, 1) * sm),
    "ow_08": follow(np.clip(-zc, 0, 1.5) / 1.5 * sm),
    "w_uw_07": follow(np.clip(-zc - 0.8, 0, 1) * sm),
    "s_z_15": follow(sib_n * np.clip(env * 2, 0, 1)),
    "p_b_m_21": follow(closure, up=0.8, down=0.5),
}
print(f"voice {duration:.2f}s -> {n_frames} frames", flush=True)


# ---------------------------------------------------------------- one character instance
def lid_network(nt, bsdf, values, lid_rgb, eye_coat=0.6):
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_type, attr.attribute_name = "GEOMETRY", "eye"
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(attr.outputs["Vector"], sep.inputs[0])
    u, v, idn = sep.outputs
    blink = None
    for k, val in enumerate(values, 1):
        cmp = nt.nodes.new("ShaderNodeMath")
        cmp.operation = "COMPARE"
        nt.links.new(idn, cmp.inputs[0])
        cmp.inputs[1].default_value, cmp.inputs[2].default_value = float(k), 0.5
        term = mnode(nt, "MULTIPLY", cmp.outputs[0], val)
        blink = term if blink is None else mnode(nt, "ADD", blink, term)
    uu, vv = mnode(nt, "MULTIPLY", u, u), mnode(nt, "MULTIPLY", v, v)
    inside = mnode(nt, "MULTIPLY", mnode(nt, "SUBTRACT", 1.05, mnode(nt, "ADD", uu, vv)), 10.0, clamp=True)
    edge = mnode(nt, "ADD", mnode(nt, "SUBTRACT", 1.08, mnode(nt, "MULTIPLY", blink, 2.2)), mnode(nt, "MULTIPLY", uu, 0.3))
    dv = mnode(nt, "SUBTRACT", v, edge)
    lid = mnode(nt, "MULTIPLY", inside, mnode(nt, "ADD", mnode(nt, "MULTIPLY", dv, 20.0), 0.5, clamp=True))
    crease = mnode(nt, "MULTIPLY", inside, mnode(nt, "SUBTRACT", 1.0, mnode(nt, "MULTIPLY", mnode(nt, "ABSOLUTE", dv), 6.0), clamp=True))
    crease = mnode(nt, "MULTIPLY", crease, mnode(nt, "MULTIPLY", blink, 20.0, clamp=True))
    coord = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value = 60.0, 6.0
    nt.links.new(coord.outputs["Object"], nz.inputs["Vector"])
    mott = color_mix(nt, "MULTIPLY")
    sock(mott.inputs, "Factor", "VALUE").default_value = 1.0
    sock(mott.inputs, "A").default_value = (*lid_rgb, 1)
    nt.links.new(mnode(nt, "ADD", mnode(nt, "MULTIPLY", nz.outputs["Fac"], 0.8), 0.6), sock(mott.inputs, "B"))
    dome = color_mix(nt, "MULTIPLY")
    sock(dome.inputs, "Factor", "VALUE").default_value = 1.0
    nt.links.new(sock(mott.outputs, "Result"), sock(dome.inputs, "A"))
    nt.links.new(mnode(nt, "SUBTRACT", 1.0, mnode(nt, "MULTIPLY", mnode(nt, "ADD", uu, vv), 0.5, clamp=True)), sock(dome.inputs, "B"))
    bc = bsdf.inputs["Base Color"]
    base_src = bc.links[0].from_socket if bc.links else None
    mixb = color_mix(nt)
    nt.links.new(lid, sock(mixb.inputs, "Factor", "VALUE"))
    if base_src:
        nt.links.new(base_src, sock(mixb.inputs, "A"))
    else:
        sock(mixb.inputs, "A").default_value = bc.default_value
    nt.links.new(sock(dome.outputs, "Result"), sock(mixb.inputs, "B"))
    dark = color_mix(nt, "MULTIPLY")
    nt.links.new(mnode(nt, "MULTIPLY", crease, 0.7), sock(dark.inputs, "Factor", "VALUE"))
    nt.links.new(sock(mixb.outputs, "Result"), sock(dark.inputs, "A"))
    sock(dark.inputs, "B").default_value = (0.12, 0.1, 0.08, 1)
    rin = bsdf.inputs["Roughness"]
    rsrc = rin.links[0].from_socket if rin.links else rin.default_value
    nt.links.new(float_mix(nt, lid, rsrc, 0.75), rin)
    open_eye = mnode(nt, "MULTIPLY", inside, mnode(nt, "SUBTRACT", 1.0, lid))
    nt.links.new(mnode(nt, "MULTIPLY", open_eye, eye_coat), bsdf.inputs["Coat Weight"])
    # the baked detail normal map carries the iris rings; fade it out under a closed lid so
    # the lid reads as skin, not a tinted cover over the eye
    nin = bsdf.inputs["Normal"]
    if nin.links and nin.links[0].from_node.type == "NORMAL_MAP":
        nmap = nin.links[0].from_node
        strength = nmap.inputs["Strength"].default_value
        nt.links.new(mnode(nt, "MULTIPLY", mnode(nt, "SUBTRACT", 1.0, lid), strength), nmap.inputs["Strength"])
    return sock(dark.outputs, "Result")


def import_props(path, k, s, location, yaw):
    """Furniture the character was posed against (couch, console): placed with the same scale and offset as the
    character, under a static parent so it does not sway or breathe with the character."""
    still = bpy.data.objects.new(f"char{k}_props", None)
    scene.collection.objects.link(still)
    still.scale = (s, s, s)
    still.location = location
    still.rotation_euler = (0, 0, yaw)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    for o in [o for o in bpy.data.objects if o not in before]:
        if o.type != "MESH":
            bpy.data.objects.remove(o)
            continue
        mw = o.matrix_world.copy()
        o.parent = still
        o.matrix_parent_inverse.identity()
        o.matrix_basis = mw
    return still


def build_instance(k, inst):
    A = json.load(open(inst["anim"])) if inst.get("anim") and os.path.exists(inst["anim"]) else {}
    gpath = os.path.join(os.path.dirname(inst.get("anim") or ""), "game_anims.json")
    G = json.load(open(gpath)) if os.path.exists(gpath) else {}
    slots = {a["slot"]: a for a in G.get("ambient", [])}
    seed = inst.get("seed", 11 * k + 3)
    obj = import_glb(inst["model"], f"char{k}")
    V = verts(obj)
    lo, hi = V.min(0), V.max(0)
    c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    s = inst.get("width", 1.0) / (hi[0] - lo[0])
    if obj.get("import_arms"):
        return build_skinned(k, inst, A, obj, c, s, (hi - lo) * s, seed)
    # move/scale through the object transform and apply it: this also updates shape keys,
    # which a direct vertex write would leave behind
    obj.location = Vector(-c * s)
    obj.scale = (s, s, s)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=True)
    obj.select_set(False)
    if A.get("reshape"):
        reshape(obj, A["reshape"])
    jaw_info = carve_mouth(obj, A["jaw"]) if A.get("jaw") else None
    V = verts(obj)
    Wd, Ht = V[:, 0].ptp(), V[:, 2].ptp()
    xmin, ymin = V[:, 0].min(), V[:, 1].min()
    faces = [tuple(p.vertices) for p in obj.data.polygons]
    bvh = BVHTree.FromPolygons([tuple(v) for v in V], faces)

    def point(x, z, inward=0.0):
        """Normalized front-view position -> surface point (pushed inward by a fraction of the width)."""
        X, Z = xmin + x * Wd, z * Ht
        hit = bvh.ray_cast(Vector((X, ymin - 1.0, Z)), Vector((0, 1, 0)))
        if hit[0] is None:
            d = (V[:, 0] - X) ** 2 + (V[:, 2] - Z) ** 2
            p = V[np.argmin(d)].copy()
        else:
            p = np.array(hit[0])
        p[1] += inward * Wd
        return p

    n_v = len(V)
    # ---- eyes
    eyes = A.get("eyes", [])
    if eyes:
        attr = np.tile([5.0, 5.0, 0.0], (n_v, 1))
        best = np.full(n_v, np.inf)
        for j, e in enumerate(eyes, 1):
            ctr = point(e["x"], e["z"])
            rx = e["r"] * Wd
            rz = e.get("ry", e["r"]) * Wd
            u, v = (V[:, 0] - ctr[0]) / rx, (V[:, 2] - ctr[2]) / rz
            d2 = u ** 2 + v ** 2
            # 1.5 radii: with 3, the regions of two close eyes met, and triangles spanning both interpolated into a
            # stray lid patch between the Utwig's eyes
            take = (d2 < 2.25) & (np.abs(V[:, 1] - ctr[1]) < 1.5 * rx) & (d2 < best)
            attr[take] = np.stack([u[take], v[take], np.full(take.sum(), j)], axis=1)
            best[take] = d2[take]
        a = obj.data.attributes.new("eye", "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", attr.ravel())
    # ---- mouth: shape key + gap attribute
    mouth = A.get("mouth")
    talk = A.get("talk", ["mouth"] if mouth else ["body"])
    if not inst.get("speaker", True):
        talk = []
    if mouth:
        mc = point(mouth["x"], mouth["z"])
        hw = max(mouth["w"] / 2 * Wd, 1e-4)
        # opening scales with the mouth's height, not its width: wide mouths should part, not gape
        hh = max(mouth.get("h", 0.05) / 2 * Wd, 0.15 * hw)
        mu, mv = (V[:, 0] - mc[0]) / hw, (V[:, 2] - mc[2]) / hh
        front = V[:, 1] < mc[1] + 0.6 * hw
        across = np.clip(1 - mu ** 2, 0, 1) ** 0.7 * front
        drop = 0.55 * hh
        dz = np.where(mv < 0, -drop * np.exp(-(mv / 1.6) ** 2), 0.3 * drop * np.exp(-(mv / 1.0) ** 2)) * across
        obj.shape_key_add(name="Basis")
        sk = obj.shape_key_add(name="mouth_open")
        D = V.copy()
        D[:, 2] += dz
        D[:, 1] += 0.15 * hh * np.exp(-(mv / 0.8) ** 2) * across  # lips part slightly inward
        sk.data.foreach_set("co", D.ravel())
        gap = np.exp(-(mv / 0.45) ** 2) * across ** 1.5
        ga = obj.data.attributes.new("mouth_gap", "FLOAT", "POINT")
        ga.data.foreach_set("value", gap.astype(np.float32))
        if "mouth" in talk:
            vals = np.minimum(1.0, 0.03 + 0.95 * sm)
            for i in range(0, n_frames, 1):
                sk.value = float(vals[i])
                sk.keyframe_insert("value", frame=i + 1)
    # ---- models that bring their own face shape keys (MPFB humans): blink + lip sync
    keys = obj.data.shape_keys.key_blocks if obj.data.shape_keys else {}
    if "shapekeys" in talk or ("blink" in keys and not eyes):
        drive_face(keys, inst, seed)
    # ---- glows
    glows = A.get("glows", [])
    for j, gdef in enumerate(glows):
        gc = point(gdef["x"], gdef["z"])
        d = np.linalg.norm(V - gc, axis=1) / max(gdef["r"] * Wd, 1e-4)
        ga = obj.data.attributes.new(f"glow{j}", "FLOAT", "POINT")
        ga.data.foreach_set("value", (1 - smoothstep(0.5, 1.0, d)).astype(np.float32))
    # ---- materials
    sss = PROFILE_SSS.get(SPEC.get("profile", "skin"), 0.05)
    for slot in obj.material_slots:
        m = slot.material
        nt = m.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Coat Weight"].default_value = 0.0
        bsdf.inputs["Subsurface Weight"].default_value = sss
        bsdf.inputs["Subsurface Radius"].default_value = (0.5, 0.25, 0.2)
        bsdf.inputs["Subsurface Scale"].default_value = 0.02 * Wd
        base = bsdf.inputs["Base Color"].links[0].from_socket if bsdf.inputs["Base Color"].links else None
        # optional see-through body (gas bags, jellies): anim.json "material": {"alpha": 0.35,
        # "transmission": 0.6, "inner_glow": 1.5} makes the surface translucent and lights it from inside
        mat = A.get("material", {})
        if mat.get("crystal"):
            make_crystal(obj, m, bsdf, base, mat["crystal"], V)
        if any(k in mat for k in ("alpha", "transmission", "roughness", "inner_glow")):
            bsdf.inputs["Transmission Weight"].default_value = mat.get("transmission", 0.0)
            bsdf.inputs["Roughness"].default_value = mat.get("roughness", 0.15)
            if bsdf.inputs["Roughness"].links:
                nt.links.remove(bsdf.inputs["Roughness"].links[0])
            if "alpha" in mat:
                bsdf.inputs["Alpha"].default_value = mat["alpha"]
                m.surface_render_method = "BLENDED"
                m.use_backface_culling = False
            if mat.get("inner_glow") and base is not None:
                nt.links.new(base, bsdf.inputs["Emission Color"])
                bsdf.inputs["Emission Strength"].default_value = mat["inner_glow"]
        if eyes and A.get("blink", "independent") != "none":
            vals = []
            together = A.get("blink") == "together"
            shared = None
            for j, e in enumerate(eyes):
                if together and shared is not None:
                    vals.append(shared)
                    continue
                vn = nt.nodes.new("ShaderNodeValue")
                # every frame: a blink is shut for under two frames, and keys on every other frame could skip it
                key_values(vn, blink_curve(blink_track(np.random.default_rng(seed * 100 + j), duration), t), every=1)
                vals.append(vn.outputs[0])
                shared = vn.outputs[0]
            lid_rgb = eyes[0].get("lid_rgb", [0.25, 0.22, 0.18])
            base = lid_network(nt, bsdf, vals, lid_rgb)
        if mouth and base is not None:
            ga = nt.nodes.new("ShaderNodeAttribute")
            ga.attribute_type, ga.attribute_name = "GEOMETRY", "mouth_gap"
            ov = nt.nodes.new("ShaderNodeValue")
            key_values(ov, np.minimum(1.0, 0.03 + 0.95 * sm) if "mouth" in talk else np.zeros(n_frames), every=1)
            f = mnode(nt, "MULTIPLY", mnode(nt, "MULTIPLY", ga.outputs["Fac"], ov.outputs[0]), 1.6, clamp=True)
            mx = color_mix(nt)
            nt.links.new(f, sock(mx.inputs, "Factor", "VALUE"))
            nt.links.new(base, sock(mx.inputs, "A"))
            sock(mx.inputs, "B").default_value = (0.035, 0.008, 0.008, 1)
            base = sock(mx.outputs, "Result")
        if A.get("cover") and base is not None:
            base = cover_patches(obj, nt, base, A["cover"], V)
        if base is not None:
            nt.links.new(base, bsdf.inputs["Base Color"])
        if glows:
            em = None
            for j, gdef in enumerate(glows):
                at = nt.nodes.new("ShaderNodeAttribute")
                at.attribute_type, at.attribute_name = "GEOMETRY", f"glow{j}"
                st = nt.nodes.new("ShaderNodeValue")
                per = gdef.get("period_s", 1.6)
                track = 0.4 + 0.3 * (0.5 + 0.5 * np.sin(2 * np.pi * t / per + j))
                if gdef.get("talk") and "glow" in talk:
                    if inst.get("speaker", True):
                        track = 0.08 + 1.3 * sm  # dim between phrases so quiet frames read as quiet
                    else:
                        track = 0.15 + 0.1 * (0.5 + 0.5 * np.sin(2 * np.pi * t / (per * 2) + j))  # listeners idle dimly
                if gdef.get("burst"):  # flares with the scene's shared bursts; "base": 0 keeps it dark between them
                    track = track * gdef.get("base", 1.0) + BURST * gdef.get("burst_gain", 1.2)
                key_values(st, track * gdef.get("strength", 1.0))
                cm = color_mix(nt)
                sock(cm.inputs, "A").default_value = (0, 0, 0, 1)
                sock(cm.inputs, "B").default_value = (*gdef.get("rgb", [1, 0.8, 0.4]), 1)
                nt.links.new(mnode(nt, "MULTIPLY", at.outputs["Fac"], st.outputs[0]), sock(cm.inputs, "Factor", "VALUE"))
                if em is None:
                    em = sock(cm.outputs, "Result")
                else:
                    add = color_mix(nt, "ADD")
                    sock(add.inputs, "Factor", "VALUE").default_value = 1.0
                    nt.links.new(em, sock(add.inputs, "A"))
                    nt.links.new(sock(cm.outputs, "Result"), sock(add.inputs, "B"))
                    em = sock(add.outputs, "Result")
            nt.links.new(em, bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 5.0
            cr = nt.nodes.get("crystal_bsdf")
            if cr is not None:
                # glows light the crystal from inside: crystal emission = texture * inner_glow + glow * 1.2. Seen
                # straight through clear crystal, the opaque shader's x5 burned the Probe's core glow to a white disc.
                k = cr.inputs["Emission Strength"].default_value
                cr.inputs["Emission Strength"].default_value = 1.0
                parts_ = []
                if cr.inputs["Emission Color"].links:
                    inner = color_mix(nt, "MULTIPLY")
                    sock(inner.inputs, "Factor", "VALUE").default_value = 1.0
                    nt.links.new(cr.inputs["Emission Color"].links[0].from_socket, sock(inner.inputs, "A"))
                    sock(inner.inputs, "B").default_value = (k, k, k, 1)
                    parts_.append(sock(inner.outputs, "Result"))
                else:  # a fixed crystal tint ("rgb") has no texture link: keep its inner light as a constant colour
                    c0 = cr.inputs["Emission Color"].default_value
                    const = color_mix(nt, "MULTIPLY")
                    sock(const.inputs, "Factor", "VALUE").default_value = 1.0
                    sock(const.inputs, "A").default_value = (c0[0], c0[1], c0[2], 1)
                    sock(const.inputs, "B").default_value = (k, k, k, 1)
                    parts_.append(sock(const.outputs, "Result"))
                g5 = color_mix(nt, "MULTIPLY")
                sock(g5.inputs, "Factor", "VALUE").default_value = 1.0
                nt.links.new(em, sock(g5.inputs, "A"))
                sock(g5.inputs, "B").default_value = (1.2, 1.2, 1.2, 1)
                parts_.append(sock(g5.outputs, "Result"))
                out_c = parts_[0]
                if len(parts_) == 2:
                    add = color_mix(nt, "ADD")
                    sock(add.inputs, "Factor", "VALUE").default_value = 1.0
                    nt.links.new(parts_[0], sock(add.inputs, "A"))
                    nt.links.new(parts_[1], sock(add.inputs, "B"))
                    out_c = sock(add.outputs, "Result")
                nt.links.new(out_c, cr.inputs["Emission Color"])
    # ---- rig: root + one bone per part
    parts = A.get("parts", [])
    arm_data = bpy.data.armatures.new(f"char{k}_rig")
    arm = bpy.data.objects.new(f"char{k}_rig", arm_data)
    scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    pivot = np.array([0.0, 0.0, Ht * A.get("idle", {}).get("pivot_z", 0.0)])
    root = arm_data.edit_bones.new("root")
    root.head, root.tail = Vector(pivot), Vector(pivot + [0, 0, 0.3 * Ht])
    bone_pts = []
    for j, p in enumerate(parts):
        r = p.get("r", 0.08) * Wd
        a_ = point(*p["anchor"], inward=0.25 * p.get("r", 0.08))
        b_ = point(*p["tip"])
        # "anchor_d"/"tip_d": depth from the front in model widths (side grid) for hinges inside the head
        if "anchor_d" in p:
            a_[1] = ymin + p["anchor_d"] * Wd
        if "tip_d" in p:
            b_[1] = ymin + p["tip_d"] * Wd
        if np.linalg.norm(b_ - a_) < 1e-3 * Wd:
            b_ = a_ + np.array([0, 0, 0.05 * Wd])
        eb = arm_data.edit_bones.new(f"p{j}")
        eb.head, eb.tail = Vector(a_), Vector(b_)
        eb.parent = root
        bone_pts.append((a_, b_, r))
    # chains: limbs made of several bones solved by IK toward a target (a Vux arm reaching onto its console)
    chains = A.get("chains", [])
    chain_bones = []
    for ci, ch in enumerate(chains):
        ra, rb = point(*ch["root"]), point(*ch["tip"])
        nb = ch.get("bones", 4)
        prev = root
        names = []
        for bi in range(nb):
            eb = arm_data.edit_bones.new(f"c{ci}_{bi}")
            eb.head = Vector(ra + (rb - ra) * bi / nb)
            eb.tail = Vector(ra + (rb - ra) * (bi + 1) / nb)
            eb.parent = prev
            eb.use_connect = bi > 0
            prev = eb
            names.append(eb.name)
        chain_bones.append((ra, rb, names))
    jaw_bone = None
    if jaw_info:
        J = A["jaw"]
        qa, qb, qc = jaw_info["z_of_x"]
        mxn = (jaw_info["x0"] + jaw_info["x1"]) / 2
        lip = point(mxn, qa * mxn * mxn + qb * mxn + qc)
        hinge = lip + np.array([0.0, J.get("hinge_depth", 0.14) * Wd, J.get("hinge_dz", 0.01) * Wd])
        eb = arm_data.edit_bones.new("jaw")
        eb.head = Vector(hinge)
        eb.tail = Vector(lip + np.array([0.0, 0.0, -J.get("chin_drop", 0.06) * Wd]))
        eb.roll = 0.0
        eb.parent = root
        jaw_bone = "jaw"
    bpy.ops.object.mode_set(mode="OBJECT")
    xn = (V[:, 0] - xmin) / Wd
    zn = V[:, 2] / Ht

    def gate_weights(g):
        """Which vertices a part may move (0..1). Parts fused to their neighbours by the image-to-3D model (a trunk
        on a robe, an arm on a sleeve) must not drag them, so a gate limits the part to its own region:
        x_min/x_max/z_min/z_max in front-grid units with a soft edge, and front_of: within "box" only the vertices
        in front of the body surface behind the part (estimated from the frontmost vertices in a ring around the
        box), so a trunk hanging over a robe moves and the robe behind it does not."""
        w = np.ones(n_v)
        sft = g.get("soft", 0.02)
        if "x_min" in g:
            w *= smoothstep(g["x_min"] - sft, g["x_min"] + sft, xn)
        if "x_max" in g:
            w *= 1 - smoothstep(g["x_max"] - sft, g["x_max"] + sft, xn)
        if "z_min" in g:
            w *= smoothstep(g["z_min"] - sft, g["z_min"] + sft, zn)
        if "z_max" in g:
            w *= 1 - smoothstep(g["z_max"] - sft, g["z_max"] + sft, zn)
        if "side_band" in g:
            # a region read off the side grid (front_grid.py --side): depth d from the frontmost point in model
            # widths, between two lines z = z0 + slope * d, in front of d_max. The Yehat's lower mandible lies over its
            # chest in the front view; seen from the side it is a clean band below the gape.
            sb = g["side_band"]
            dn = (V[:, 1] - V[:, 1].min()) / Wd
            sd = sb.get("soft", 0.004)
            zlo = sb["lo"][0] + sb["lo"][1] * dn
            zhi = sb["hi"][0] + sb["hi"][1] * dn
            w *= (smoothstep(zlo - sd, zlo + sd, zn) * (1 - smoothstep(zhi - sd, zhi + sd, zn))
                  * (1 - smoothstep(sb["d_max"] - sd, sb["d_max"] + sd, dn))
                  * smoothstep(sb.get("d_min", -1.0) - sd, sb.get("d_min", -1.0) + sd, dn))
            if "x" in sb:
                w *= (np.abs(xn - sb["x"][0]) <= sb["x"][1])
            print(f"gate side_band: {int((w > 0.5).sum())} vertices", flush=True)
        if "front_of" in g:
            bx0, bz0, bx1, bz1 = g["box"]
            inb = (xn > bx0) & (xn < bx1) & (zn > bz0) & (zn < bz1)
            rw = g.get("ring", 0.04)
            ring = (xn > bx0 - rw) & (xn < bx1 + rw) & (zn > bz0 - rw) & (zn < bz1 + rw) & ~inb
            # the body surface around the box: per small cell, the frontmost ring vertex
            cells = {}
            for i in np.where(ring)[0]:
                key = (int(xn[i] / 0.01), int(zn[i] / 0.01))
                if key not in cells or V[i, 1] < V[cells[key], 1]:
                    cells[key] = i
            idx = np.array(list(cells.values()))
            A_ = np.c_[np.ones(len(idx)), V[idx, 0], V[idx, 2]]
            coef = np.linalg.lstsq(A_, V[idx, 1], rcond=None)[0]
            surf = coef[0] + coef[1] * V[:, 0] + coef[2] * V[:, 2]
            margin = g["front_of"] * Wd
            w *= inb * smoothstep(0.0, margin, surf - V[:, 1])
            print(f"gate front_of: {int((w > 0.5).sum())} vertices in front of the body in {g['box']}", flush=True)
        return w

    for j, (a_, b_, r) in enumerate(bone_pts):
        # "stretch": lengthen a gated part along its anchor-tip axis (the Yehat's beak came out too short); vertices
        # move in proportion to how far along the part they are, so the root stays attached
        k_ = parts[j].get("stretch")
        if k_ and parts[j].get("gate"):
            d, tt = seg(V, a_, b_)
            gw = gate_weights(parts[j]["gate"]) * (1 - smoothstep(1.6 * r, 2.4 * r, d))
            L = np.linalg.norm(b_ - a_)
            delta = ((k_ - 1) * L * np.clip(tt, 0, 1) * gw)[:, None] * ((b_ - a_) / L)[None, :]
            keys = obj.data.shape_keys.key_blocks if obj.data.shape_keys else []
            for kb in keys:
                co = np.empty(n_v * 3)
                kb.data.foreach_get("co", co)
                kb.data.foreach_set("co", (co.reshape(-1, 3) + delta).ravel())
            co = np.empty(n_v * 3)
            obj.data.vertices.foreach_get("co", co)
            obj.data.vertices.foreach_set("co", (co.reshape(-1, 3) + delta).ravel())
            obj.data.update()
            V[:] = V + delta
            bpy.ops.object.mode_set(mode="EDIT")
            eb = arm_data.edit_bones[f"p{j}"]
            eb.tail = Vector(a_ + (b_ - a_) * k_)
            bpy.ops.object.mode_set(mode="OBJECT")
            bone_pts[j] = (a_, a_ + (b_ - a_) * k_, r)
            print(f"stretch {parts[j]['name']}: x{k_}, {int((gw > 0.5).sum())} vertices", flush=True)
    Wt = []
    for j, (a_, b_, r) in enumerate(bone_pts):
        d, tt = seg(V, a_, b_)
        g = parts[j].get("gate")
        if g:
            # gated parts move as a whole region, ramping up from the anchor; the radius only caps stray reach
            if parts[j].get("rigid"):
                # a stiff piece (the Chmmr's wand) turns as a whole about its joint instead of bending
                Wt.append(gate_weights(g))
            else:
                Wt.append(gate_weights(g) * (1 - smoothstep(1.6 * r, 2.4 * r, d)) * np.clip(tt * 1.5, 0, 1) ** 0.7)
        else:
            Wt.append((1 - smoothstep(0.45 * r, r, d)) * np.clip(tt * 1.2, 0, 1) ** 0.8)
    for ci, (ra, rb, names) in enumerate(chain_bones):
        g = gate_weights(chains[ci].get("gate", {}))
        L = np.linalg.norm(rb - ra)
        ax = (rb - ra) / L
        tv = np.clip(((V - ra) @ ax) / L, 0, 1) * len(names)  # position along the limb, in bones
        for bi in range(len(names)):
            hat = np.clip(1 - np.abs(tv - (bi + 0.5)), 0, 1)  # smooth hand-over between neighbouring bones
            if bi == 0:
                hat = np.where(tv < 0.5, 1.0, hat)
            if bi == len(names) - 1:
                hat = np.where(tv > bi + 0.5, 1.0, hat)
            Wt.append(g * hat)
    if jaw_bone:
        # the lower jaw: everything below the lip line inside the jaw box, full weight a few mm under the line (so the
        # lower teeth and lip move rigidly), half weight at the corners, nothing behind the hinge
        J = A["jaw"]
        qa, qb, qc = jaw_info["z_of_x"]
        x0j, x1j = jaw_info["x0"], jaw_info["x1"]
        line_z = qa * xn * xn + qb * xn + qc
        pad = J.get("x_pad", 0.04)
        hard = J.get("hard_edge", False)
        # hard_edge: everything under the lip line is jaw and everything above is head, so the teeth on each side stay
        # rigid; a soft ramp let faces with partial weights stretch into strands (Arilou) and bent the Shofixti's
        # lower incisors
        below = (line_z - zn > 0).astype(float) if hard else smoothstep(0.0, 0.003 * Wd / Ht, line_z - zn)
        inx = smoothstep(x0j - pad, x0j + pad, xn) * (1 - smoothstep(x1j - pad, x1j + pad, xn))
        chin = smoothstep(J["chin_z"] - 0.03, J["chin_z"] + 0.02, zn)
        hinge_y = arm_data.bones["jaw"].head_local.y
        front = 1 - smoothstep(hinge_y - 0.04 * Wd, hinge_y, V[:, 1])
        u = np.clip(np.abs(xn - (x0j + x1j) / 2) / max(1e-6, (x1j - x0j) / 2), 0, 1.5)
        # hard_edge mouths taper: the jaw weight falls to 0 at the corners so the lips stretch there like skin and
        # the opening is lens-shaped (a uniform hinge cut a square slot into the Arilou's smile)
        corner = 1 - smoothstep(0.45, 1.0, u) if J.get("hard_edge") else 1 - 0.5 * smoothstep(0.75, 1.1, u)
        wj = below * inx * chin * front * corner
        # faces whose corners are partly on the jaw and partly on the head would stretch between the upper and lower
        # teeth into long streaks when the jaw opens; inside the mouth they are cut, so the mesh parts at the lip line
        # (FACES_ONLY keeps vertex indices stable for the weights)
        # only near the lip line: at the chin, where the jaw weight fades out, a cut opened a seam under the lower lip
        band = max(J.get("cavity", 0.05) / 2, 0.01) * Wd / Ht
        ins = (xn > x0j + 0.01) & (xn < x1j - 0.01) & (np.abs(zn - line_z) < band)
        if J.get("hard_edge"):
            ins &= u < 0.8
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        cut = [f for f in bm.faces if f.material_index != len(obj.data.materials) - 1
               and all(ins[v.index] for v in f.verts)
               and np.ptp([wj[v.index] for v in f.verts]) > 0.35
               and (not hard or len({bool(below[v.index] > 0.5) for v in f.verts}) == 2)]  # only faces across the line
        bmesh.ops.delete(bm, geom=cut, context="FACES_ONLY")
        if hard:  # put the parted seam on the smooth lip curve: the upper rim just above it, the lower rim just below
            seam = J.get("seam", 0.0015) * Wd
            for v in bm.verts:
                i = v.index
                if ins[i] and any(e.is_boundary for e in v.link_edges) and abs(zn[i] - line_z[i]) < 0.006 * Wd / Ht:
                    zl = line_z[i] * Ht
                    v.co.z = zl - seam if wj[i] > 0.5 else zl + seam
        bm.to_mesh(obj.data)
        bm.free()
        print(f"jaw: {int((wj > 0.5).sum())} vertices on the lower jaw, {len(cut)} bridging faces cut", flush=True)
        Wt.append(wj)
    Wt = np.array(Wt).reshape(len(Wt), n_v)
    tot = Wt.sum(0)
    over = tot > 1
    Wt[:, over] /= tot[over]
    root_w = np.clip(1 - Wt.sum(0), 0, 1)
    bone_names = [f"p{j}" for j in range(len(bone_pts))] + [n for _, _, names in chain_bones for n in names]
    if jaw_bone:
        bone_names.append(jaw_bone)
    for name, w in [("root", root_w)] + list(zip(bone_names, Wt)):
        vg = obj.vertex_groups.new(name=name)
        q = np.round(w * 20) / 20
        for level in np.unique(q):
            if level > 0:
                vg.add(np.where(q == level)[0].tolist(), float(level), "REPLACE")
    obj.parent = arm
    for hn in obj.get("crystal_hulls", []):  # cut crystals ride on the root bone with the body
        ho = bpy.data.objects[hn]
        mw = ho.matrix_world.copy()
        ho.parent = arm
        ho.parent_type = "BONE"
        ho.parent_bone = "root"
        ho.matrix_world = mw
    for an in obj.get("import_arms", []):  # imported skeleton rides along under our rig
        ia = bpy.data.objects[an]
        ia.parent = arm
    mod = obj.modifiers.new("armature", "ARMATURE")
    mod.object = arm
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
    # chain targets: an empty per chain at its reach point, IK on the last bone; "work" moves the target in small
    # taps and slides, so the hand works the console
    for ci, (ra, rb, names) in enumerate(chain_bones):
        ch = chains[ci]
        rx, rz, fwd = ch["reach"]
        tgt = point(rx, rz)
        tgt[1] -= fwd * Wd
        emp = bpy.data.objects.new(f"char{k}_reach{ci}", None)
        bpy.context.scene.collection.objects.link(emp)
        emp.parent = arm
        emp.location = Vector(tgt)
        ik = arm.pose.bones[names[-1]].constraints.new("IK")
        ik.target = emp
        ik.chain_count = len(names)
        wk = ch.get("work", {})
        amp = wk.get("amp", 0.0) * Wd
        if amp:
            per = wk.get("period_s", 1.4)
            nx_, nz_ = noise(t, 1 / per, seed + 70 + ci), noise(t, 1 / per * 1.3, seed + 80 + ci)
            for i in range(0, n_frames, 2):
                tap = max(0.0, math.sin(2 * math.pi * t[i] / per + ci * 1.7)) ** 6  # lift and press
                emp.location = Vector((tgt[0] + amp * nx_[i], tgt[1] + 0.6 * amp * nz_[i], tgt[2] + 0.8 * amp * tap))
                emp.keyframe_insert("location", frame=i + 1)
    if jaw_bone and talk:
        # the jaw hinges open with the voice; "open_deg" at full loudness, a small bias so it rarely closes to a seam
        J = A["jaw"]
        pbj = arm.pose.bones["jaw"]
        amp_j = math.radians(J.get("open_deg", 14)) * J.get("open_sign", 1)
        for i in range(0, n_frames, 2):
            pbj.rotation_euler = (amp_j * min(1.0, sm[i] * 1.15), 0.0, 0.0)
            pbj.keyframe_insert("rotation_euler", frame=i + 1)
    # ---- motion
    idle = A.get("idle", {})
    sway = math.radians(idle.get("sway_deg", 1.5))
    breath = idle.get("breath", 0.012)
    body_talk = "body" in talk
    for i in range(0, n_frames, 2):
        tt_ = t[i]
        pb = arm.pose.bones["root"]
        lean = (0.6 * slow[i] if inst.get("speaker", True) else 0.0)
        pb.rotation_euler = (sway * (noise(np.array([tt_]), 0.12, seed)[0] + lean),
                             sway * 0.5 * noise(np.array([tt_]), 0.09, seed + 1)[0],
                             sway * 0.8 * noise(np.array([tt_]), 0.1, seed + 2)[0])
        sc = 1 + breath * math.sin(2 * math.pi * tt_ / 3.6) + (0.02 * sm[i] if body_talk else 0)
        pb.scale = (sc, sc, sc)
        if idle.get("float"):  # floating beings bob slowly up and down (fraction of their height)
            pb.location = (0.0, idle["float"] * Ht * math.sin(2 * math.pi * tt_ / idle.get("float_period_s", 4.0)), 0.0)
            pb.keyframe_insert("location", frame=i + 1)
        pb.keyframe_insert("rotation_euler", frame=i + 1)
        pb.keyframe_insert("scale", frame=i + 1)
    for j, p in enumerate(parts):
        n_ = n_frames
        act = (np.clip(0.15 + 1.1 * sm, 0, 1.2) if (p.get("talk") and "parts" in talk)
               else bursts(slots.get(p.get("slot")), n_, seed + 17 * j))
        amp = math.radians(p.get("amp", 8))
        per = max(0.2, p.get("period_s", 2.0))
        mo = p.get("motion", "sway")
        f = 1 / per
        nx, nz = noise(t, f, seed + 31 * j), noise(t, f * 0.8, seed + 31 * j + 5)
        pb = arm.pose.bones[f"p{j}"]
        for i in range(0, n_, 2):
            a = act[i]
            rx = rz = 0.0
            sc = 1.0
            if mo == "sway":
                rx, rz = amp * a * nx[i], amp * a * nz[i]
            elif mo == "wave":
                rx = amp * a * math.sin(2 * math.pi * t[i] * f + j)
                rz = 0.3 * amp * a * nz[i]
            elif mo == "curl":
                rx = amp * a * (0.5 + 0.5 * nx[i])
                rz = 0.4 * amp * a * nz[i]
            elif mo == "bob":
                rx = 0.5 * amp * a * math.sin(2 * math.pi * t[i] * f + j)
            elif mo == "pulse":
                sc = 1 + p.get("amp", 6) / 100 * a * (0.5 + 0.5 * math.sin(2 * math.pi * t[i] * f + j))
            pb.rotation_euler = (rx, 0.0, rz)
            pb.scale = (sc, sc, sc)
            pb.keyframe_insert("rotation_euler", frame=i + 1)
            pb.keyframe_insert("scale", frame=i + 1)
    if A.get("hangers"):
        bpy.context.view_layer.update()
        add_hangers(arm, obj, A, point, Wd, Ht, k)
    # ---- place in the world
    arm.location = Vector(inst.get("pos", [0, 0, 0]))
    arm.rotation_euler = (0, 0, math.radians(inst.get("yaw", 0)))
    if inst.get("props"):
        # the model was moved by -c*s and scaled by s (applied), then placed by the rig object
        still = import_props(inst["props"], k, s, Vector(-c * s), 0.0)
        still.parent = arm
    print(f"  instance {k}: {os.path.basename(inst['model'])} w {Wd:.2f} h {Ht:.2f} eyes {len(eyes)} "
          f"mouth {bool(mouth)} parts {len(parts)} glows {len(glows)} talk {talk}", flush=True)
    return arm, obj, Wd, Ht


def drive_face(keys, inst, seed):
    """Blink and lip sync on a model's own face shape keys (MPFB humans)."""
    if "blink" in keys:
        bc = blink_curve(blink_track(np.random.default_rng(seed * 100), duration, gap=(2.0, 5.0)), t)
        for i in range(n_frames):
            keys["blink"].value = float(bc[i])
            keys["blink"].keyframe_insert("value", frame=i + 1)
    if inst.get("speaker", True) and all(v in keys for v in VISEMES):
        # visemes carry the shape of the mouth; a modest jawOpen follows loudness
        # MPFB's bright-vowel and sibilant targets pull the lips back over the teeth; at full
        # weight speech reads as a grimace, so they are scaled down and the jaw carries more
        gain = {"ey_eh_uh_04": 0.45, "y_iy_ih_ix_06": 0.3, "s_z_15": 0.45, "aa_ah_ax_01": 0.85}
        tracks = {name: tr * gain.get(name, 1.0) for name, tr in VISEMES.items()}
        if "jawOpen" in keys:
            tracks["jawOpen"] = follow(np.clip(0.42 * sm, 0, 0.42))
        for name, tr in tracks.items():
            kb = keys[name]
            for i in range(n_frames):
                kb.value = float(np.clip(tr[i], 0, 1))
                kb.keyframe_insert("value", frame=i + 1)
        print("  lip sync visemes:", {k: round(float(v.max()), 2) for k, v in tracks.items()}, flush=True)
    elif "mouth_open" in keys and inst.get("speaker", True):
        mo = np.minimum(1.0, 0.75 * sm)
        for i in range(n_frames):
            keys["mouth_open"].value = float(mo[i])
            keys["mouth_open"].keyframe_insert("value", frame=i + 1)


def build_skinned(k, inst, A, obj, c, s, size, seed):
    """A model with its own skeleton and face shape keys (MPFB human): place it with a parent empty,
    drive blink/mouth_open keys, and sway/breathe the empty."""
    fit = bpy.data.objects.new(f"char{k}_fit", None)
    scene.collection.objects.link(fit)
    for o in [obj] + [bpy.data.objects[n] for n in obj.get("import_arms", [])]:
        o.parent = fit
        o.matrix_parent_inverse.identity()
    # measure the posed (armature-deformed) body in world space, not the bind-pose vertices
    bpy.context.view_layer.update()
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    P = np.array([ev.matrix_world @ v.co for v in me.vertices])
    ev.to_mesh_clear()
    lo, hi = P.min(0), P.max(0)
    s = inst.get("width", 1.0) / (hi[0] - lo[0])
    size = (hi - lo) * s
    pos = np.array(inst.get("pos", [0, 0, 0]), float)
    fit.scale = (s, s, s)
    fit.location = Vector(pos - s * np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]))
    fit.rotation_euler = (0, 0, math.radians(inst.get("yaw", 0)))
    if inst.get("props"):
        import_props(inst["props"], k, s, Vector(fit.location), fit.rotation_euler.z)
    keys = obj.data.shape_keys.key_blocks if obj.data.shape_keys else {}
    drive_face(keys, inst, seed)
    idle = A.get("idle", {})
    sway = math.radians(idle.get("sway_deg", 0.8))
    yaw0 = math.radians(inst.get("yaw", 0))
    for i in range(0, n_frames, 2):
        fit.rotation_euler = (sway * noise(np.array([t[i]]), 0.12, seed)[0], sway * 0.5 * noise(np.array([t[i]]), 0.09, seed + 1)[0],
                              yaw0 + sway * noise(np.array([t[i]]), 0.1, seed + 2)[0])
        fit.keyframe_insert("rotation_euler", frame=i + 1)
    print(f"  instance {k}: skinned {os.path.basename(inst['model'])} keys {list(keys.keys())[:6]}", flush=True)
    return fit, obj, float(size[0]), float(size[2])


def build_windowed(k, inst):
    """"talk_window": [t0, t1] seconds: this instance hears only that stretch of the voice (the Zoq speaks the first
    line and the Pik answers in the second), so each one's talk motion follows its own words."""
    global sm, slow
    if "talk_window" not in inst:
        return build_instance(k, inst)
    keep = (sm, slow)
    t0, t1 = inst["talk_window"]
    gate = smoothstep(t0 - 0.1, t0 + 0.1, t) * (1 - smoothstep(t1 - 0.1, t1 + 0.1, t))
    sm, slow = sm * gate, slow * gate
    try:
        return build_instance(k, inst)
    finally:
        sm, slow = keep


chars = [build_windowed(k, inst) for k, inst in enumerate(SPEC["instances"])]
bpy.context.view_layer.update()
for k_, inst_ in enumerate(SPEC["instances"]):
    if inst_.get("hat"):
        add_hat(chars[k_][0], chars[k_][2], chars[k_][3], inst_["hat"], k_)
for c in scene.objects:
    if c.type == "MESH":
        for slot in c.material_slots:
            slot.material.use_backface_culling = False

# ---------------------------------------------------------------- framing
xs, zs, ys = [], [], []
for arm, obj, Wd, Ht in chars:
    p = np.array(arm.location)
    xs += [p[0] - Wd / 2, p[0] + Wd / 2]
    zs += [p[2], p[2] + Ht]
    ys.append(p[1])
x0, x1, z0, z1 = min(xs), max(xs), min(zs), max(zs)
cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
camc = SPEC.get("camera", {})
lens = camc.get("lens", 35)
fill = camc.get("fill", 0.8)
half = 18.0 / lens
D = max((x1 - x0) / 2 / fill / half, (z1 - z0) / 2 / (fill * 0.95) / (half * 9 / 16))
yfront = min(ys)  # camera distance D is measured to the subjects themselves
cam_data = bpy.data.cameras.new("cam")
cam_data.lens = lens
cam_data.shift_x = camc.get("shift_x", 0.0)  # lens shift: >0 puts the subject left of centre
cam_data.dof.use_dof = True
cam_data.dof.aperture_fstop = camc.get("fstop", 4.0)  # higher keeps the plate sharp; at 4 the Mycon lava looked low-res
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
target = Vector((cx, np.mean(ys), cz + camc.get("aim_z", 0.0) * (z1 - z0)))
elev = camc.get("elev", 0.08) * (z1 - z0)
cam.location = Vector((cx, yfront - D, target.z + elev))
cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
# camera move: by default a slow 5% push over the clip. "push": {"to": distance factor at the end, "aim_z": aim at
# the end (fraction of subject height above centre), "start_s", "end_s"} makes a real move, e.g. the Pkunk starts on
# the whole floating bird and closes in on its head.
push = camc.get("push", {})
p_to = push.get("to", 0.95)
t0 = max(1, int(push.get("start_s", 0.0) * FPS) + 1)
t1 = min(n_frames, int(push["end_s"] * FPS) + 1) if "end_s" in push else n_frames
target_end = Vector((cx, np.mean(ys), cz + push.get("aim_z", camc.get("aim_z", 0.0)) * (z1 - z0)))
cam_start = cam.location.copy()
cam_end = target_end + (Vector((cx, yfront - D, target_end.z + elev)) - target_end) * p_to
for f in sorted({1, t0, t1, n_frames}):
    u = 0.0 if f <= t0 else (1.0 if f >= t1 else (f - t0) / max(1, t1 - t0))
    u = u * u * (3 - 2 * u)  # ease in and out
    tg = target.lerp(target_end, u)
    cam.location = cam_start.lerp(cam_end, u)
    cam.rotation_euler = (tg - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)
cam_data.dof.focus_distance = (target_end - cam_end).length
scene.camera = cam

# ---------------------------------------------------------------- animated plate
def plate_mask(mspec, W, H, px):
    """Soft 0..1 mask over the plate (numpy, row 0 = bottom, matching UV v) from a colour range and a box.
    mspec: {"hue": [h0, h1] (0..1, wraps if h0 > h1), "sat": min, "val": [min, max], "box": [u0, v0, u1, v1], "blur": px}."""
    r_, g_, b_ = px[..., 0], px[..., 1], px[..., 2]
    mx_, mn_ = px[..., :3].max(-1), px[..., :3].min(-1)
    d_ = np.maximum(mx_ - mn_, 1e-6)
    hue = np.where(mx_ == r_, ((g_ - b_) / d_) % 6, np.where(mx_ == g_, (b_ - r_) / d_ + 2, (r_ - g_) / d_ + 4)) / 6
    sat = (mx_ - mn_) / np.maximum(mx_, 1e-6)
    m = np.ones((H, W))
    if "hue" in mspec:
        h0, h1 = mspec["hue"]
        m = m * (((hue >= h0) & (hue <= h1)) if h0 <= h1 else ((hue >= h0) | (hue <= h1)))
    if "sat" in mspec:
        m = m * np.clip((sat - mspec["sat"]) / 0.1 + 0.5, 0, 1)
    if "val" in mspec:
        v0, v1 = mspec["val"] if isinstance(mspec["val"], list) else (mspec["val"], 9.0)
        m = m * np.clip((mx_ - v0) / 0.08 + 0.5, 0, 1) * np.clip((v1 - mx_) / 0.08 + 0.5, 0, 1)
    if "box" in mspec:
        u0, v0_, u1, v1_ = mspec["box"]
        uu = (np.arange(W) + 0.5) / W
        vv = (np.arange(H) + 0.5) / H
        m = m * ((uu[None, :] >= u0) & (uu[None, :] <= u1) & (vv[:, None] >= v0_) & (vv[:, None] <= v1_))
    for nb in mspec.get("not_box", []):  # areas left alone (the Arilou's planet under its galaxy)
        u0, v0_, u1, v1_ = nb
        uu = (np.arange(W) + 0.5) / W
        vv = (np.arange(H) + 0.5) / H
        m = m * ~((uu[None, :] >= u0) & (uu[None, :] <= u1) & (vv[:, None] >= v0_) & (vv[:, None] <= v1_))
    b = int(mspec.get("blur", 6))
    for _ in range(2 if b > 0 else 0):  # separable box blur twice so flow and pulse edges do not tear
        c = np.cumsum(np.pad(m, ((0, 0), (b + 1, b))), axis=1)
        m = (c[:, 2 * b + 1:] - c[:, :-2 * b - 1]) / (2 * b + 1)
        c = np.cumsum(np.pad(m, ((b + 1, b), (0, 0))), axis=0)
        m = (c[2 * b + 1:, :] - c[:-2 * b - 1, :]) / (2 * b + 1)
    return np.clip(m, 0, 1)


def float_image(name, arr3, W, H):
    im = bpy.data.images.new(name, W, H, alpha=True, float_buffer=True)
    im.colorspace_settings.name = "Non-Color"
    rgba = np.ones((H, W, 4), np.float32)
    rgba[..., :3] = arr3
    im.pixels.foreach_set(rgba.ravel())
    im.file_format = "OPEN_EXR"  # packed as PNG, negative flow would clip to 0 when the saved .blend is rendered
    im.pack()
    return im


def plate_fx(nt, em, img, fxs, strength):
    """Animate the plate. Effects are listed in camera "plate_fx":
    {"type": "flow", "mask": {...}, "dir": [du, dv] (UV per second), "swirl": {"center": [u, v], "speed": UV/s},
     "noise": UV/s of smooth random drift, "period": s}: the masked region streams (lava, rising plasma, a turning
     galaxy). Flow-map technique: two copies of the plate displaced along the flow, half a period apart, cross-faded
     so neither is seen when it jumps back, so the image never smears without limit.
    {"type": "pulse", "mask": {...}, "amp": extra brightness, "period": s, "random_phase": bool (each spot on its own
     beat, for twinkling dots), "sharp": exponent (higher = brief flashes), "burst": bool (flare with the shared bursts)}."""
    W, H = img.size
    px = np.array(img.pixels[:], np.float32).reshape(H, W, 4)
    sw, sh = W // 2, H // 2  # masks and flow are smooth: half resolution is enough
    small = px[::2, ::2][:sh, :sw]
    asp = W / H
    tnode = nt.nodes.new("ShaderNodeValue")  # seconds
    for f in (1, n_frames):
        tnode.outputs[0].default_value = (f - 1) / FPS
        tnode.outputs[0].keyframe_insert("default_value", frame=f)
    for fc in nt.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    T = tnode.outputs[0]
    uvn = nt.nodes.new("ShaderNodeTexCoord").outputs["UV"]
    flow = np.zeros((sh, sw, 3), np.float32)
    adv = np.zeros((sh, sw, 3), np.float32)  # "advect": plain drift over the whole clip, no cross-fade (distinct dots)
    period = 4.0
    U, V = np.meshgrid((np.arange(sw) + 0.5) / sw, (np.arange(sh) + 0.5) / sh)
    rng = np.random.default_rng(5)
    for fx in fxs:
        if fx.get("type") != "flow":
            continue
        m = plate_mask(fx.get("mask", {}), sw, sh, small)
        vx = np.full((sh, sw), fx.get("dir", [0, 0])[0], np.float32)
        vy = np.full((sh, sw), fx.get("dir", [0, 0])[1], np.float32)
        sp = fx.get("swirl")
        if sp:
            dx, dy = (U - sp["center"][0]) * asp, V - sp["center"][1]
            if "omega" in sp:  # rigid turn, radians per second
                vx = vx - dy * sp["omega"] / asp
                vy = vy + dx * sp["omega"]
            else:
                rr = np.maximum(np.hypot(dx, dy), 1e-3)
                vx = vx + (-dy / rr) * sp["speed"] / asp
                vy = vy + (dx / rr) * sp["speed"]
        if fx.get("noise"):
            out_ = []
            for k in range(2):
                gi = rng.normal(size=(sh // 40 + 2, sw // 40 + 2))
                gi = np.kron(gi, np.ones((40, 40)))[:sh, :sw]
                for _ in range(2):
                    c = np.cumsum(np.pad(gi, ((0, 0), (31, 30))), axis=1)
                    gi = (c[:, 61:] - c[:, :-61]) / 61
                    c = np.cumsum(np.pad(gi, ((31, 30), (0, 0))), axis=0)
                    gi = (c[61:, :] - c[:-61, :]) / 61
                out_.append(fx["noise"] * gi / max(1e-6, np.abs(gi).max()))
            vx, vy = vx + out_[0], vy + out_[1]
        tgt = adv if fx.get("advect") else flow
        tgt[..., 0] += vx * m
        tgt[..., 1] += vy * m
        if not fx.get("advect"):
            period = fx.get("period", period)

    def tex_at(vec):
        tx = nt.nodes.new("ShaderNodeTexImage")
        tx.image = img
        tx.extension = "EXTEND"
        nt.links.new(vec, tx.inputs["Vector"])
        return tx.outputs["Color"]

    if np.abs(adv).max() > 0:
        atex = nt.nodes.new("ShaderNodeTexImage")
        atex.image = float_image("plate_advect", adv, sw, sh)
        nt.links.new(uvn, atex.inputs["Vector"])
        sc = nt.nodes.new("ShaderNodeVectorMath")
        sc.operation = "SCALE"
        nt.links.new(atex.outputs["Color"], sc.inputs[0])
        nt.links.new(T, sc.inputs["Scale"])
        sub = nt.nodes.new("ShaderNodeVectorMath")
        sub.operation = "SUBTRACT"
        nt.links.new(uvn, sub.inputs[0])
        nt.links.new(sc.outputs["Vector"], sub.inputs[1])
        uvn = sub.outputs["Vector"]
        print(f"  plate advect: max {np.abs(adv[..., :2]).max() * n_frames / FPS:.3f} UV over the clip", flush=True)
    if np.abs(flow).max() > 0:
        ftex = nt.nodes.new("ShaderNodeTexImage")
        ftex.image = float_image("plate_flow", flow, sw, sh)
        ftex.interpolation = "Linear"
        nt.links.new(uvn, ftex.inputs["Vector"])
        ph1 = mnode(nt, "FRACT", mnode(nt, "DIVIDE", T, period))
        ph2 = mnode(nt, "FRACT", mnode(nt, "ADD", ph1, 0.5))
        vecs = []
        for ph in (ph1, ph2):
            sc = nt.nodes.new("ShaderNodeVectorMath")
            sc.operation = "SCALE"
            nt.links.new(ftex.outputs["Color"], sc.inputs[0])
            nt.links.new(mnode(nt, "MULTIPLY", ph, period), sc.inputs["Scale"])
            sub = nt.nodes.new("ShaderNodeVectorMath")
            sub.operation = "SUBTRACT"
            nt.links.new(uvn, sub.inputs[0])
            nt.links.new(sc.outputs["Vector"], sub.inputs[1])
            vecs.append(sub.outputs["Vector"])
        c1, c2 = tex_at(vecs[0]), tex_at(vecs[1])
        blend = mnode(nt, "ABSOLUTE", mnode(nt, "SUBTRACT", 1.0, mnode(nt, "MULTIPLY", ph1, 2.0)))
        mx = color_mix(nt)
        nt.links.new(blend, sock(mx.inputs, "Factor", "VALUE"))
        nt.links.new(c1, sock(mx.inputs, "A"))
        nt.links.new(c2, sock(mx.inputs, "B"))
        col = sock(mx.outputs, "Result")
    else:
        col = tex_at(uvn)
    gain = None  # brightness = strength * (1 + sum(mask * beat * amp))
    for j, fx in enumerate([f for f in fxs if f.get("type") == "pulse"]):
        m = plate_mask(fx.get("mask", {}), sw, sh, small)
        print(f"  plate pulse {j}: mask covers {100 * m.mean():.1f}% of the plate", flush=True)
        mt = nt.nodes.new("ShaderNodeTexImage")
        mt.image = float_image(f"plate_pulse{j}", np.repeat(m[..., None], 3, -1), sw, sh)
        nt.links.new(uvn, mt.inputs["Vector"])
        mval = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(mt.outputs["Color"], mval.inputs["Color"])
        if fx.get("burst"):
            bn = nt.nodes.new("ShaderNodeValue")
            key_values(bn, BURST, every=1)
            beat = bn.outputs[0]
        else:
            ph = mnode(nt, "DIVIDE", T, fx.get("period", 2.0))
            if fx.get("random_phase"):
                nz = nt.nodes.new("ShaderNodeTexNoise")
                nz.inputs["Scale"].default_value = fx.get("phase_scale", 9.0)
                nt.links.new(uvn, nz.inputs["Vector"])
                ph = mnode(nt, "ADD", ph, mnode(nt, "MULTIPLY", nz.outputs["Fac"], 7.0))
            beat = mnode(nt, "ADD", 0.5, mnode(nt, "MULTIPLY", 0.5, mnode(nt, "SINE", mnode(nt, "MULTIPLY", ph, 2 * math.pi))))
            beat = mnode(nt, "POWER", beat, fx.get("sharp", 1.0))
        term = mnode(nt, "MULTIPLY", mnode(nt, "MULTIPLY", mval.outputs["Red"], beat), fx.get("amp", 0.8))
        gain = term if gain is None else mnode(nt, "ADD", gain, term)
    for fx in fxs:
        if fx.get("type") == "flow":
            print(f"  plate flow: max {np.abs(flow[..., :2]).max():.3f} UV/s, period {period}s", flush=True)
            break
    em.inputs["Strength"].default_value = strength
    if gain is not None:
        nt.links.new(mnode(nt, "MULTIPLY", mnode(nt, "ADD", gain, 1.0), strength), em.inputs["Strength"])
    nt.links.new(col, em.inputs["Color"])


# ---------------------------------------------------------------- backdrop and lights
plate = SPEC.get("plate")
dist_back = D * 2.2
back_y = float(np.mean(ys)) + dist_back
bw = 2 * (back_y - (yfront - D)) * half * 1.15
img = bpy.data.images.load(os.path.abspath(plate)) if plate and os.path.exists(plate) else None
asp = img.size[0] / img.size[1] if img else 16 / 9
bh = bw / asp
if bh < bw * 9 / 16 * 1.15:
    bh = bw * 9 / 16 * 1.15
    bw = bh * asp
# a raised camera looks down past the bottom of the plate (a dark band under the Vux's floor); grow the plate with it
grow = 1.0 + 2.5 * max(0.0, camc.get("elev", 0.08) - 0.1)
bw, bh = bw * grow, bh * grow
bpy.ops.mesh.primitive_plane_add(size=1, location=(cx, back_y, target.z + elev))
bd = bpy.context.active_object
bd.name = "backdrop"
bd.rotation_euler = (math.pi / 2, 0, 0)
bd.scale = (bw, bh, 1)
m = bpy.data.materials.new("backdrop")
m.use_nodes = True
nt = m.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial")
em = nt.nodes.new("ShaderNodeEmission")
em.inputs["Strength"].default_value = camc.get("plate_strength", 0.5)
if img and camc.get("plate_fx"):
    plate_fx(nt, em, img, camc["plate_fx"], camc.get("plate_strength", 0.5))
elif img:
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
nt.links.new(em.outputs[0], out.inputs["Surface"])
bd.data.materials.append(m)
bd.visible_shadow = False

# "haze": layers of the plate's bright wisps between the camera and (or among) the subjects, so beings that live
# inside a nebula (the Slylandro) sit in it, with gas drifting across them. Each layer: {"at": position from the
# frontmost subject (0) toward the camera (1), negative for behind the backmost one (in half camera distances), "alpha", "scale": image zoom, "offset": [u, v],
# "drift": [u, v] image units per second, "lo"/"hi": LINEAR luminance range that fades from clear to full wisp; sRGB 0.58 is linear 0.3}.
for hj, hz in enumerate(camc.get("haze", []) if img else []):
    # measured from the frontmost subject toward the camera, or from the backmost one away from it: measured
    # from the mean depth, a front layer for the Slylandro landed behind the big one in front
    at_ = hz.get("at", 0.5)
    hy = yfront - at_ * D if at_ >= 0 else max(ys) - at_ * D * 0.5
    dist = hy - (yfront - D)
    hw = 2 * dist * half * 1.3
    bpy.ops.mesh.primitive_plane_add(size=1, location=(cx, hy, target.z + elev))
    ho = bpy.context.active_object
    ho.name = f"haze{hj}"
    ho.rotation_euler = (math.pi / 2, 0, 0)
    ho.scale = (hw, hw * 9 / 16 * 1.3, 1)
    ho.visible_shadow = False
    hm = bpy.data.materials.new(f"haze{hj}")
    hm.use_nodes = True
    hm.surface_render_method = "BLENDED"
    hn = hm.node_tree
    hn.nodes.clear()
    hout = hn.nodes.new("ShaderNodeOutputMaterial")
    tc = hn.nodes.new("ShaderNodeTexCoord")
    mp = hn.nodes.new("ShaderNodeMapping")
    sc_ = hz.get("scale", 1.0)
    mp.inputs["Scale"].default_value = (1 / sc_, 1 / sc_, 1)
    off = hz.get("offset", [0.0, 0.0])
    dr = hz.get("drift", [0.0, 0.0])
    for f in (1, n_frames):
        tt_ = (f - 1) / FPS
        mp.inputs["Location"].default_value = (off[0] + dr[0] * tt_, off[1] + dr[1] * tt_, 0)
        mp.inputs["Location"].keyframe_insert("default_value", frame=f)
    for fc in (hm.node_tree.animation_data.action.fcurves if hm.node_tree.animation_data else []):
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    tx = hn.nodes.new("ShaderNodeTexImage")
    tx.image = img
    tx.extension = "MIRROR"
    hn.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    hn.links.new(mp.outputs["Vector"], tx.inputs["Vector"])
    bw_ = hn.nodes.new("ShaderNodeRGBToBW")
    hn.links.new(tx.outputs["Color"], bw_.inputs["Color"])
    ramp = hn.nodes.new("ShaderNodeMapRange")
    ramp.interpolation_type = "SMOOTHSTEP"
    ramp.inputs["From Min"].default_value = hz.get("lo", 0.45)
    ramp.inputs["From Max"].default_value = hz.get("hi", 0.85)
    ramp.inputs["To Max"].default_value = hz.get("alpha", 0.5)
    hn.links.new(bw_.outputs["Val"], ramp.inputs["Value"])
    hem = hn.nodes.new("ShaderNodeEmission")
    hem.inputs["Strength"].default_value = camc.get("plate_strength", 0.5) * hz.get("glow", 1.4)
    hn.links.new(tx.outputs["Color"], hem.inputs["Color"])
    tr = hn.nodes.new("ShaderNodeBsdfTransparent")
    mx = hn.nodes.new("ShaderNodeMixShader")
    hn.links.new(ramp.outputs["Result"], mx.inputs["Fac"])
    hn.links.new(tr.outputs[0], mx.inputs[1])
    hn.links.new(hem.outputs[0], mx.inputs[2])
    hn.links.new(mx.outputs[0], hout.inputs["Surface"])
    ho.data.materials.append(hm)

couch = camc.get("couch")
if couch:  # a padded couch under reclining subjects (the Syreen lies on one in the original)
    cw, ch = (x1 - x0) * 1.15, max(0.12 * (x1 - x0), 0.05)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(cx, float(np.mean(ys)) + 0.05 * cw, z0 - ch / 2 + 0.01 * cw))
    cobj = bpy.context.active_object
    cobj.name = "couch"
    cobj.scale = (cw, 0.45 * cw, ch)
    bev = cobj.modifiers.new("bevel", "BEVEL")
    bev.width, bev.segments = 0.4 * ch, 6
    cobj.modifiers.new("smooth", "SUBSURF").levels = 1
    for poly in cobj.data.polygons:
        poly.use_smooth = True
    cm = bpy.data.materials.new("couch")
    cm.use_nodes = True
    cb = cm.node_tree.nodes["Principled BSDF"]
    cb.inputs["Base Color"].default_value = (*couch.get("rgb", [0.12, 0.03, 0.2]), 1)
    cb.inputs["Roughness"].default_value = 0.7
    cb.inputs["Sheen Weight"].default_value = 0.8
    cb.inputs["Sheen Tint"].default_value = (0.8, 0.6, 1.0, 1)
    cobj.data.materials.append(cm)

table = camc.get("table")
if table:  # a round council table in front of the subjects (the Spathi Safe Ones sit at one)
    tw = (x1 - x0) * table.get("width", 1.1)
    th = (z1 - z0) * table.get("height", 0.38)
    tz = z0 + th
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=tw / 2, depth=0.06 * tw,
                                        location=(cx, yfront - 0.225 * tw + 0.05 * tw, tz))
    top = bpy.context.active_object
    top.name = "table"
    top.scale = (1.0, 0.45, 1.0)
    bev = top.modifiers.new("bevel", "BEVEL")
    bev.width, bev.segments = 0.012 * tw, 4
    for poly in top.data.polygons:
        poly.use_smooth = True
    tm = bpy.data.materials.new("table")
    tm.use_nodes = True
    tb = tm.node_tree.nodes["Principled BSDF"]
    tb.inputs["Base Color"].default_value = (*table.get("rgb", [0.78, 0.74, 0.62]), 1)
    tb.inputs["Roughness"].default_value = table.get("roughness", 0.35)
    top.data.materials.append(tm)
    if table.get("rim_rgb"):  # a metal band round the top edge (the Vux console has a gold rim)
        bpy.ops.mesh.primitive_torus_add(major_segments=128, minor_segments=12, major_radius=tw / 2,
                                         minor_radius=0.022 * tw, location=top.location)
        rim = bpy.context.active_object
        rim.name = "table_rim"
        rim.scale = (1.0, 0.45, 1.0)
        for poly in rim.data.polygons:
            poly.use_smooth = True
        rm = bpy.data.materials.new("table_rim")
        rm.use_nodes = True
        rb_ = rm.node_tree.nodes["Principled BSDF"]
        rb_.inputs["Base Color"].default_value = (*table["rim_rgb"], 1)
        rb_.inputs["Metallic"].default_value = 1.0
        rb_.inputs["Roughness"].default_value = 0.3
        rim.data.materials.append(rm)
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=0.36 * tw, depth=th,
                                        location=(cx, yfront - 0.225 * tw + 0.05 * tw, z0 + th / 2))
    leg = bpy.context.active_object
    leg.scale = (1.0, 0.45, 1.0)
    for poly in leg.data.polygons:
        poly.use_smooth = True
    if table.get("cutouts"):
        table_cutouts([top, leg], chars, table["cutouts"], tz)
    if table.get("items"):
        table_items(table["items"], (cx, yfront - 0.175 * tw), tw, 0.45 * tw, tz + 0.03 * tw)
    leg.data.materials.append(tm)

world = bpy.data.worlds.new("world")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.02, 0.02, 0.025, 1)
scene.world = world


def sun(name, energy, direction, color):
    data = bpy.data.lights.new(name, "SUN")
    data.energy, data.color = energy, color
    data.angle = math.radians(8)
    o = bpy.data.objects.new(name, data)
    o.rotation_euler = Vector(direction).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(o)


sun("key", 3.2, (0.55, 0.75, -0.55), (1.0, 0.9, 0.8))
sun("fill", 0.9, (-0.7, 0.6, -0.1), (0.75, 0.82, 1.0))
sun("rim", 3.5, (-0.2, -0.9, -0.35), (0.9, 0.85, 1.0))
sun("front", 1.1, tuple(target - cam.location), (1.0, 0.95, 0.9))  # soft fill from the camera so faces read
if any(m.node_tree and m.node_tree.nodes.get("crystal_bsdf") for m in bpy.data.materials):
    # a light from the camera is mirrored straight back by any facet facing the camera: on the Slylandro Probe's
    # flat, slightly bumpy gem table it burned a white disc. It still lights the crystal diffusely through emission
    # and fill; its reflection goes.
    bpy.data.lights["front"].specular_factor = 0.0

scene.render.engine = "BLENDER_EEVEE_NEXT"
scene.eevee.taa_render_samples = 16
scene.eevee.use_shadows = True
scene.render.resolution_x, scene.render.resolution_y = 1280, 720
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.render.image_settings.file_format = "PNG"

if PREVIEW:
    stem = os.path.splitext(OUT_BLEND)[0]
    for f in PREVIEW:
        scene.frame_set(f)
        scene.render.filepath = f"{stem}_preview_{f:04d}.png"
        bpy.ops.render.render(write_still=True)
        print("WROTE", scene.render.filepath, flush=True)
else:
    for im in bpy.data.images:  # keep the .blend self-contained (plate, baked textures)
        if im.source == "FILE" and not im.packed_file:
            im.pack()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(OUT_BLEND), compress=True)
    print("SAVED", OUT_BLEND, n_frames, flush=True)
