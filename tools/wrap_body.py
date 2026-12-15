"""Wrap an MPFB body onto a generated body target as a shape key (Blender, headless, CPU only).

    export BLENDER_USER_RESOURCES=<blender_user_dir>
    nice -n 10 <blender> -b <human.blend> --python-exit-code 1 \\
        -P tools/wrap_body.py -- --target <work_root>/commander_body/mv.glb \\
        --out <wrapped.blend> --report <report.json> [--debug-dir <dir>]

Use from another Blender script:

    import wrap_body
    V, F = wrap_body.load_target(path)              # world-space vertices (M,3) and triangles (K,3)
    report = wrap_body.wrap_body(body, rig, V, F)   # adds the "fit_wrap" shape key to `body`

What it does
------------
The result is ONE shape key on the existing MPFB body mesh (default name "fit_wrap", value 1.0, relative to
Basis). Vertex, edge and face counts, UVs, vertex groups and weights, every other shape key and the rig are not
touched, so the rigged character keeps posing, talking and blinking. build_human.py treats shape keys named "fit" or
"fit_*" as structural (bake_posed_copy keeps them switched on for exports), so "fit_wrap" ships in the glb as part of
the body.

Shape key semantics (read from build_human.py / fit_shape.py): the rest shape is Basis + sum(value * (key - Basis))
over the keys, in the body object's local coordinates. The existing "fit" key and the $md macro keys stay on; the new
key's offset is (target - current mix), so the mix with fit_wrap at 1.0 equals the wrapped shape. Running the tool
again replaces fit_wrap and computes against the mix WITHOUT the old fit_wrap.

Why not a closest-point shrinkwrap
----------------------------------
A closest-point projection snaps vertices of an A-posed arm to whatever surface is nearest: inner arm to the
ribs, armpit to the lat, the shoulder to the neck. The tool instead builds an anatomical correspondence:

 1. Pose alignment. The source is put in a comparable pose: only the arm chains (upperarm, lowerarm, hand, fingers)
    are rotated about the shoulder and elbow joints, by linear blend skinning with the body's own vertex-group
    weights, to the target's arm directions. Directions are either given (--arm-dirs, world frame) or estimated:
    sample points along the source arm bones must lie inside the target at a depth that matches the source arm radius,
    which separates "arm" from "torso" because torso interior is much deeper than an arm (coordinate search over
    shoulder and elbow directions, no closest-point snapping). The target is scaled to the source stature, rotated
    about the vertical axis (--yaw auto tests 0/90/180/270), and shifted so feet and torso centre agree.
 2. Correspondence by skeleton-anchored rays. Every vertex belongs to the torso or to one arm by skin weights
    (blended near the shoulder). Its ray starts on that region's bone polyline (spine for the torso, shoulder-elbow-
    wrist for an arm) and passes through the vertex. The first outward-facing target surface along that ray
    inside a window (0.3 rho .. rho + max-grow) is the corresponding point. Rays start inside the limb, so an arm
    ray meets the arm's own skin first; the torso behind it is never reached. Rays whose own-limb skin is absent
    (arms fused to the torso in the target) are marked invalid and filled by diffusion from valid neighbours.
 3. Slice-centre shift. Per region and bone-slice the mean of the radial offsets of 8 angular sectors estimates
    how far the target's cross-section centre is from the source's (pose or placement error); the ray origins move
    there (max --max-shift) so a sideways error does not appear as swelling on one side and shrinking on the other.
 4. Cleanup. Spike rejection against neighbours, diffusion fill of invalid vertices, a few Laplacian passes on the
    offset field (not on the surface), then multiplication by the boundary fade.
 5. Un-posing. The offset field is converted to rest space with the inverse of each vertex's blended skinning matrix,
    so the key is a rest-pose key and the real rig poses it later.

Boundary fade (multiplies the offset, so continuity to the unfitted mesh is smooth):
    head and neck  1 below neck_01.head.z - 0.06, 0 above neck_01.head.z + 0.02 (--neck-fade)
    waist          0 below spine_01.head.z - 0.04, 1 above spine_02.head.z + 0.03 (--waist-fade z0,z1)
    wrists         1 until 55% of the forearm, 0 from 95% (--wrist-fade f0,f1)
    region         sum of skin weights of spine_02, spine_03, clavicles, 0.5 * spine_01, upperarms, lowerarms
                   (hands, fingers, legs, head and neck bones carry no fit weight)
Hard-protected vertices (offset exactly 0): everything outside the "body" vertex group (MPFB HelperGeometry,
JointCubes, helper-* and joint-* groups), plus ears, lips, scalp, nails and genitals.

Rig preservation vs fitting joints
----------------------------------
The rig is never edited. MPFB places bones from the JointCubes helper vertices of the shape-key mix; those vertices are
protected, so removing and re-adding the builtin rig on the wrapped body gives identical joints. The consequence: the
shoulder, elbow and wrist POSITIONS stay the MPFB ones, only the skin around them takes the target's volume. Target
joint positions are used only for the comparable pose (arm directions), never to move bones. Garments, eyes and
teeth that build_human.py fitted before this key existed do not follow it (the head is protected, so eyes and
teeth are fine; garments over the torso need cling_garment again or a shirtless build).

World coordinates
-----------------
Everything is computed in world space with body.matrix_world (source) and the importer's world transform (target,
glTF Y-up becomes Blender Z-up). MPFB faces -Y and its left arm (upperarm_l) is at +X. Deltas are written back in the
body's local space (inverse linear part of matrix_world). The Hunyuan GLB is usually normalised to a unit box, so
--scale auto matches stature (z extent of the "body" group against the target's z extent); pass --scale explicitly when
the target has hair, a hat or a base plate that changes its height.
The body object may be moved anywhere in the scene (translation is handled: placement and left/right are measured
against the source itself). A body turned off the world axes is not placed reliably by --yaw auto, which tries 0/90/180/
270 degrees and centres the torso by the x/y extent of the waist-to-chest band, whose arms move that centre by
centimetres when the arm pose differs; for such a rig reset its rotation, or check the reported warnings.

CLI options (after "--"):
    --target PATH         glb/gltf/obj/ply target mesh (required)
    --body NAME           body object (default: object with a "body" vertex group and shape keys)
    --rig NAME            armature (default: the body's Armature modifier object)
    --key NAME            shape key name (default fit_wrap)
    --strength F          key value and offset multiplier (default 1.0)
    --yaw auto|DEG        target rotation about vertical axis, applied after scaling (default auto)
    --scale auto|F        uniform scale of the target mesh (default auto)
    --shift X,Y,Z|auto    translation added after yaw (default auto: feet to feet, torso centre to torso centre)
    --arm-dirs auto|FILE  JSON {"l": {"upper": [x,y,z], "fore": [x,y,z]}, "r": {...}} unit directions
                          shoulder->elbow and elbow->wrist of the target in the ALIGNED frame (default auto)
    --z-landmarks FILE    JSON {"target": [z...], "source": [z...]}: piecewise linear z warp of the aligned target
    --max-grow M          largest outward growth along a ray (default 0.14)
    --max-shift M         largest slice-centre shift (default 0.04)
    --smooth N            Laplacian passes on the offset (default 4)
    --floater-area F      drop target components with less than F of the largest component's area (default 0.02)
    --neck-fade / --waist-fade Z0,Z1 / --wrist-fade F0,F1 / --protect-groups A,B
    --out FILE.blend      save the wrapped scene here (the opened .blend is never overwritten)
    --report FILE.json    write the alignment and fit report
    --debug-dir DIR       write aligned target and posed source as OBJ files for inspection
    --refine-arms auto|yes|no  turn the arm bones by the drift of the target's slice centres (default: yes for
                          estimated directions, no for --arm-dirs files)
    --estimate-only       align and report arm directions, add no key
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

try:
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree
except ImportError:  # imported for its numpy helpers outside Blender
    bpy = None

T0 = time.time()
KEY_DEFAULT = "fit_wrap"
FINGERS = ("index", "middle", "ring", "pinky", "thumb")
TORSO_BONES = ("pelvis", "spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r", "neck_01")
FIT_WEIGHT = {"spine_01": 1.0, "spine_02": 1.0, "spine_03": 1.0, "clavicle_l": 1.0, "clavicle_r": 1.0,
              "upperarm_l": 1.0, "upperarm_r": 1.0, "lowerarm_l": 1.0, "lowerarm_r": 1.0}
PROTECT_GROUPS = ("HelperGeometry", "JointCubes", "ears", "lips", "scalp", "fingernails", "toenails", "genitals")
PROTECT_PREFIXES = ("joint-", "helper-")


def log(*a):
    print("[wrap_body %5.1fs]" % (time.time() - T0), *a, flush=True)


# --------------------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------------------

def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def rot_between(a, b):
    """Smallest rotation matrix taking unit vector a onto unit vector b."""
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if c < -0.999999:
        axis = unit(np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0]))
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1.0 + c)


def rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def dir_from_angles(side_sign, abduction_deg, flexion_deg):
    """Unit vector pointing down and outward: abduction from straight down in the coronal plane, flexion forward (-Y)."""
    a, f = math.radians(abduction_deg), math.radians(flexion_deg)
    return unit([side_sign * math.sin(a) * math.cos(f), -math.sin(f), -math.cos(a) * math.cos(f)])


def angles_from_dir(side_sign, d):
    d = unit(d)
    return (math.degrees(math.atan2(side_sign * d[0], -d[2])), math.degrees(math.asin(np.clip(-d[1], -1, 1))))


def nb_sum(X, I, J, N):
    """Sum of neighbour values over the edge list (I[k], J[k])."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        return np.bincount(I, X[J], N) + np.bincount(J, X[I], N)
    out = np.zeros_like(X)
    for k in range(X.shape[1]):
        out[:, k] = np.bincount(I, X[J, k], N) + np.bincount(J, X[I, k], N)
    return out


def nearest_on_polyline(P, poly):
    """Closest point on a polyline for each of P (N,3): point, arc length, unit tangent, endpoint-clamped flag."""
    poly = np.asarray(poly, float)
    seg = poly[1:] - poly[:-1]
    ln = np.linalg.norm(seg, axis=1)
    cum = np.r_[0.0, np.cumsum(ln)]
    best_d = np.full(len(P), np.inf)
    best = np.zeros((len(P), 3))
    best_pos = np.zeros(len(P))
    best_tau = np.zeros((len(P), 3))
    clamped = np.zeros(len(P), bool)
    for k in range(len(seg)):
        t = np.clip(((P - poly[k]) @ seg[k]) / (ln[k] ** 2), 0.0, 1.0)
        q = poly[k] + t[:, None] * seg[k]
        d = np.linalg.norm(P - q, axis=1)
        better = d < best_d - 1e-12
        best_d[better] = d[better]
        best[better] = q[better]
        best_pos[better] = cum[k] + t[better] * ln[k]
        best_tau[better] = seg[k] / ln[k]
        clamped[better] = ((t[better] <= 0.0) & (k == 0)) | ((t[better] >= 1.0) & (k == len(seg) - 1))
    return best, best_pos, best_tau, clamped


# --------------------------------------------------------------------------------------
# Source body
# --------------------------------------------------------------------------------------

def co_array(seq):
    a = np.empty(len(seq) * 3, dtype=np.float64)
    seq.foreach_get("co", a)
    return a.reshape(-1, 3)


def find_body(name=None):
    if name:
        return bpy.data.objects[name]
    for o in bpy.data.objects:
        if o.type == "MESH" and o.vertex_groups.get("body") and o.data.shape_keys:
            return o
    raise SystemExit("no MPFB body (mesh with a 'body' vertex group and shape keys) found; pass --body")


def find_rig(body, name=None):
    if name:
        return bpy.data.objects[name]
    for m in body.modifiers:
        if m.type == "ARMATURE" and m.object:
            return m.object
    if body.parent and body.parent.type == "ARMATURE":
        return body.parent
    raise SystemExit("no armature found for the body; pass --rig")


def rest_mix_local(body, exclude=None):
    """Rest shape in local coordinates: Basis + sum(value * (key - relative key)), muted keys and `exclude` skipped.

    Equal to what bpy's shape_key_add(from_mix=True) produces (checked by the tests), without touching the mesh."""
    sk = body.data.shape_keys
    if sk is None:
        return co_array(body.data.vertices)
    ref = sk.reference_key
    out = co_array(ref.data)
    names = {g.index: g.name for g in body.vertex_groups}
    for k in sk.key_blocks:
        if k.name == ref.name or k.name == exclude or k.mute or k.value == 0.0:
            continue
        val = min(max(k.value, k.slider_min), k.slider_max)
        delta = (co_array(k.data) - co_array(k.relative_key.data)) * val
        if k.vertex_group:
            gi = body.vertex_groups.get(k.vertex_group)
            mask = np.zeros(len(out))
            if gi is not None:
                for v in body.data.vertices:
                    for g in v.groups:
                        if g.group == gi.index:
                            mask[v.index] = g.weight
            delta = delta * mask[:, None]
        out += delta
    return out


class Source:
    """Everything the fit needs from the MPFB body and its rig, in world coordinates."""

    def __init__(self, body, rig, key, extra_protect=()):
        self.body, self.rig, self.key = body, rig, key
        me = body.data
        self.n = len(me.vertices)
        self.M = np.array(body.matrix_world)
        self.L = self.M[:3, :3]
        self.local_mix = rest_mix_local(body, exclude=key)
        self.rest = self.local_mix @ self.L.T + self.M[:3, 3]
        self.bones = [b.name for b in rig.data.bones]
        self.bone_ix = {n: i for i, n in enumerate(self.bones)}
        gnames = {g.index: g.name for g in body.vertex_groups}
        self.W = np.zeros((self.n, len(self.bones)))
        in_body = np.zeros(self.n, bool)
        prot = np.zeros(self.n, bool)
        prot_names = set(PROTECT_GROUPS) | set(extra_protect)
        for v in me.vertices:
            for g in v.groups:
                nm = gnames.get(g.group)
                if nm in self.bone_ix:
                    self.W[v.index, self.bone_ix[nm]] = g.weight
                elif nm == "body" and g.weight > 0:
                    in_body[v.index] = True
                if g.weight > 0 and nm and (nm in prot_names or nm.startswith(PROTECT_PREFIXES)):
                    prot[v.index] = True
        self.in_body = in_body
        self.protect = prot | ~in_body
        rm = rig.matrix_world
        self.head = {b.name: np.array(rm @ b.head_local) for b in rig.data.bones}
        self.tail = {b.name: np.array(rm @ b.tail_local) for b in rig.data.bones}
        ed = np.empty(len(me.edges) * 2, dtype=np.int64)
        me.edges.foreach_get("vertices", ed)
        ed = ed.reshape(-1, 2)
        keep = in_body[ed[:, 0]] & in_body[ed[:, 1]]
        self.EI, self.EJ = ed[keep, 0], ed[keep, 1]
        self.rest_bvh = None

    def wsum(self, names):
        ix = [self.bone_ix[n] for n in names if n in self.bone_ix]
        return self.W[:, ix].sum(axis=1) if ix else np.zeros(self.n)

    def side_names(self, side):
        arm = [f"upperarm_{side}", f"lowerarm_{side}", f"hand_{side}"]
        arm += [f"{f}_{i:02d}_{side}" for f in FINGERS for i in (1, 2, 3)]
        return arm

    def joints(self, side):
        return (self.head[f"upperarm_{side}"], self.head[f"lowerarm_{side}"], self.head[f"hand_{side}"])

    def side_sign(self, side):
        # relative to the other shoulder, not to x = 0: the rig object may be moved in the scene
        other = "r" if side == "l" else "l"
        return 1.0 if self.head[f"upperarm_{side}"][0] >= self.head[f"upperarm_{other}"][0] else -1.0

    def body_bvh(self):
        """BVH of the rest body surface (body group faces only)."""
        if self.rest_bvh is None:
            me = self.body.data
            me.calc_loop_triangles()
            tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
            me.loop_triangles.foreach_get("vertices", tris)
            tris = tris.reshape(-1, 3)
            tris = tris[self.in_body[tris].all(axis=1)]
            self.rest_tris = tris
            self.rest_bvh = BVHTree.FromPolygons([tuple(v) for v in self.rest], [tuple(t) for t in tris], epsilon=0.0)
        return self.rest_bvh


# --------------------------------------------------------------------------------------
# Comparable pose: arm chains by linear blend skinning
# --------------------------------------------------------------------------------------

def arm_transforms(src, arm_dirs):
    """Per-bone rigid transforms (L, t) for the arm chains and the posed joints, from absolute bone directions."""
    xf, joints = {}, {}
    for side in ("l", "r"):
        S, E, W = src.joints(side)
        du0, df0 = unit(E - S), unit(W - E)
        d = arm_dirs.get(side)
        if d is None:
            R1 = R2 = np.eye(3)
        else:
            R1 = rot_between(du0, d["upper"])
            R2 = rot_between(R1 @ df0, d["fore"])
        E2 = S + R1 @ (E - S)
        Lf = R2 @ R1
        W2 = E2 + Lf @ (W - E)
        up_t = S - R1 @ S
        fo_t = E2 - Lf @ E
        for nm in src.side_names(side):
            if nm.startswith("upperarm"):
                xf[nm] = (R1, up_t)
            else:
                xf[nm] = (Lf, fo_t)
        joints[side] = (S, E2, W2)
    return xf, joints


def skin_points(src, pts, xf):
    """Linear blend skinning of pts by the arm-chain transforms: posed points and per-vertex 3x3 linear parts."""
    P = pts.copy()
    A = np.tile(np.eye(3), (len(pts), 1, 1))
    tot = np.maximum(src.W.sum(axis=1), 1.0)
    for nm, (Lb, tb) in xf.items():
        w = src.W[:, src.bone_ix[nm]] / tot
        if not w.any():
            continue
        P += w[:, None] * (pts @ Lb.T + tb - pts)
        A += w[:, None, None] * (Lb - np.eye(3))
    return P, A


# --------------------------------------------------------------------------------------
# Target mesh
# --------------------------------------------------------------------------------------

def load_target(path):
    """Import a target mesh file and return world-space vertices (M,3) and triangles (K,3). The scene is left unchanged."""
    ext = os.path.splitext(path)[1].lower()
    before = {c: set(getattr(bpy.data, c).keys()) for c in ("objects", "meshes", "materials", "images", "textures",
                                                           "cameras", "lights", "armatures", "actions")}
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=path)
    else:
        raise SystemExit("unsupported target format " + ext)
    new = [o for o in bpy.data.objects if o.name not in before["objects"]]
    Vs, Fs, off = [], [], 0
    dg = bpy.context.evaluated_depsgraph_get()
    for o in new:
        if o.type != "MESH":
            continue
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        v = co_array(me.vertices)
        m = np.array(o.matrix_world)
        Vs.append(v @ m[:3, :3].T + m[:3, 3])
        t = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", t)
        Fs.append(t.reshape(-1, 3) + off)
        off += len(v)
        ev.to_mesh_clear()
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in ("meshes", "materials", "images", "textures", "cameras", "lights", "armatures", "actions"):
        c = getattr(bpy.data, coll)
        for nm in [k for k in c.keys() if k not in before[coll]]:
            c.remove(c[nm])
    if not Vs:
        raise SystemExit("no mesh found in " + path)
    return np.vstack(Vs), np.vstack(Fs)


def clean_target(V, F, keep_area=0.02):
    """Drop unreferenced vertices and floaters (components under keep_area of the largest) and orient faces outward."""
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]
    parent = np.arange(len(V))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, c in F:
        ra, rb, rc = find(a), find(b), find(c)
        if ra != rb:
            parent[rb] = ra
        rc = find(c)
        ra = find(a)
        if ra != rc:
            parent[rc] = ra
    root = np.array([find(i) for i in range(len(V))])
    tri_root = root[F[:, 0]]
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    comp_area = {}
    for r, a in zip(tri_root, area):
        comp_area[r] = comp_area.get(r, 0.0) + a
    big = max(comp_area.values())
    ok = np.array([comp_area[r] >= keep_area * big for r in tri_root])
    F = F[ok]
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0
    flipped = vol < 0
    if flipped:
        F = F[:, [0, 2, 1]]
    return V, F, {"triangles_dropped_as_floaters": int((~ok).sum()), "flipped_winding": bool(flipped),
                  "signed_volume": float(abs(vol))}


def make_bvh(V, F):
    return BVHTree.FromPolygons([tuple(v) for v in V], [tuple(t) for t in F], epsilon=0.0)


def body_points(src, step=5):
    """Subsample of the whole body surface in its rest pose: head, trunk, arms and legs together make the front/back
    and left/right choice of the yaw search unambiguous (the trunk alone is nearly symmetric)."""
    return src.rest[np.where(src.in_body)[0][::step]]


def trimmed_chamfer(pts, kd, keep=0.8):
    d = np.sort([kd.find(Vector(p))[2] for p in pts])
    return float(d[: max(1, int(len(d) * keep))].mean())


def align_target(src, V, yaw="auto", scale="auto", shift="auto", landmarks=None):
    """Scale, rotate about vertical and translate target vertices into the source's rest world frame.

    Returns aligned vertices and the parameters used (reusable as explicit inputs)."""
    V = np.asarray(V, float).copy()
    info = {}
    ext = V.max(axis=0) - V.min(axis=0)
    up = int(np.argmax(ext))
    if up != 2:  # the tallest axis must be vertical (Hunyuan sometimes exports with another up axis)
        perm = {0: np.array([[0, 0, -1.0], [0, 1.0, 0], [1.0, 0, 0]]), 1: np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])}[up]
        V = V @ perm.T
        info["up_axis_fixed_from"] = "xy"[up]
    body_z = src.rest[src.in_body, 2]
    h_src = float(body_z.max() - body_z.min())
    h_t = float(V[:, 2].max() - V[:, 2].min())
    s = h_src / h_t if scale == "auto" else float(scale)
    V *= s
    info["scale"] = s
    ctr = np.array([V[:, 0].mean(), V[:, 1].mean(), 0.0])
    pts_all = body_points(src)

    def place(Vc, R):
        out = (Vc - ctr) @ R.T
        out[:, 2] = Vc[:, 2]
        # feet to feet
        out[:, 2] += body_z.min() - out[:, 2].min()
        # torso centre: x from the band bbox, y from the central strip, both matched to the source's own measure
        zb0, zb1 = src.head["pelvis"][2], src.head["spine_03"][2]
        band = (out[:, 2] > zb0) & (out[:, 2] < zb1)
        sb = src.in_body & (src.wsum(["spine_01", "spine_02", "spine_03", "pelvis"]) > 0.8) & (src.rest[:, 2] > zb0) & (src.rest[:, 2] < zb1)
        # The source is measured the same way as the target and is NOT assumed to stand at x = 0: a rig object that was
        # moved in the scene (body.matrix_world translation) has its torso centre elsewhere.
        sband = src.in_body & (src.rest[:, 2] > zb0) & (src.rest[:, 2] < zb1)
        sx = 0.5 * (src.rest[sband, 0].max() + src.rest[sband, 0].min()) if sband.any() else 0.0
        strip = band & (np.abs(out[:, 0]) < 0.1)
        sstrip = sb & (np.abs(src.rest[:, 0] - sx) < 0.1)
        tx = 0.5 * (out[band, 0].max() + out[band, 0].min()) if band.any() else 0.0
        ty = 0.5 * (out[strip, 1].max() + out[strip, 1].min()) if strip.any() else 0.0
        sy = 0.5 * (src.rest[sstrip, 1].max() + src.rest[sstrip, 1].min()) if sstrip.any() else 0.0
        out[:, 0] += sx - tx
        out[:, 1] += sy - ty
        return out

    if yaw == "auto":
        best = None
        scores = {}
        for deg in (0, 90, 180, 270):
            cand = place(V, rot_z(deg))
            kd = KDTree(len(cand))
            for i, p in enumerate(cand):
                kd.insert(Vector(p), i)
            kd.balance()
            sc = trimmed_chamfer(pts_all, kd)
            scores[deg] = sc
            if best is None or sc < best[0]:
                best = (sc, deg)
        yaw_deg = best[1]
        ordered = sorted(scores.values())
        info["yaw_scores_m"] = {str(k): round(v, 4) for k, v in scores.items()}
        info["yaw_margin_m"] = round(ordered[1] - ordered[0], 4)
    else:
        yaw_deg = float(yaw)
    info["yaw_deg"] = yaw_deg
    out = place(V, rot_z(yaw_deg))
    if shift != "auto":
        out += np.asarray(shift, float)
        info["shift_explicit"] = list(map(float, shift))
    if landmarks:
        tz, sz = np.asarray(landmarks["target"], float), np.asarray(landmarks["source"], float)
        z = out[:, 2]
        w = np.interp(z, tz, sz)
        lo, hi = z < tz[0], z > tz[-1]
        w[lo] = z[lo] + (sz[0] - tz[0])
        w[hi] = z[hi] + (sz[-1] - tz[-1])
        out[:, 2] = w
        info["z_landmarks"] = landmarks
    return out, info


# --------------------------------------------------------------------------------------
# Arm direction estimate
# --------------------------------------------------------------------------------------

def signed_clearance(bvh, pts):
    """Depth of each point below the surface (positive inside, negative outside)."""
    out = np.empty(len(pts))
    for i, p in enumerate(pts):
        loc, nrm, idx, dist = bvh.find_nearest(Vector(p))
        if loc is None:
            out[i] = -1.0
        else:
            out[i] = dist if (Vector(p) - loc).dot(nrm) <= 0 else -dist
    return out


def estimate_arm_dirs(src, tgt_bvh, grid_step=5.0):
    """Arm directions of the aligned target by fitting the source arm bones inside it at matching depth.

    Cost per sample point on the bone axis: depth below the target surface, rewarded up to twice the source arm radius
    (the medial axis of a thicker, muscular arm) and penalised beyond that, because a torso interior is deeper than any
    arm and an axis dragged into the torso must pay. Outside the target costs more than anything inside. Returns
    directions per side and per-side diagnostics."""
    bvh_s = src.body_bvh()
    res, diag = {}, {}
    fr = np.linspace(0.12, 0.92, 9)
    for side in ("l", "r"):
        S, E, W = src.joints(side)
        sg = src.side_sign(side)
        Lu, Lf = np.linalg.norm(E - S), np.linalg.norm(W - E)
        rad_u = np.maximum(signed_clearance(bvh_s, S + fr[:, None] * (E - S)), 0.01)
        rad_f = np.maximum(signed_clearance(bvh_s, E + fr[:, None] * (W - E)), 0.01)

        def seg_cost(origin, d, L, rad):
            pts = origin + fr[:, None] * L * d
            c = signed_clearance(tgt_bvh, pts)
            tot = 0.0
            for ci, r in zip(c, rad):
                cap = 2.0 * r
                if ci < 0:
                    tot += 2.0 + 2.0 * (-ci / r)
                elif ci <= cap:
                    tot += 1.0 - ci / cap  # deeper is better up to the largest plausible arm radius: finds the medial axis
                else:
                    tot += 1.0 + 3.0 * (ci - cap) / cap  # deeper than any arm: inside the torso
            return tot / len(fr)
        du0 = unit(E - S)
        df0 = unit(W - E)
        th_u, ph_u = angles_from_dir(sg, du0)
        th_f, ph_f = angles_from_dir(sg, df0)
        cache = {}

        def total(tu, pu, tf, pf):
            key = (round(tu, 3), round(pu, 3), round(tf, 3), round(pf, 3))
            if key not in cache:
                du, df = dir_from_angles(sg, tu, pu), dir_from_angles(sg, tf, pf)
                E2 = S + Lu * du
                cache[key] = (seg_cost(S, du, Lu, rad_u) + seg_cost(E2, df, Lf, rad_f)
                              + 1e-5 * ((tu - th_u) ** 2 + (tf - th_f) ** 2))
            return cache[key]
        cur = [th_u, ph_u, th_f, ph_f]
        for step in (grid_step * 2, grid_step, grid_step / 2, grid_step / 4):
            for _ in range(3):
                moved = False
                for which in (0, 1, 2, 3):
                    best = (total(*cur), cur[which])
                    span = {0: 90, 1: 40, 2: 120, 3: 60}[which] if step >= grid_step * 2 else step * 3
                    for dv in np.arange(-span, span + 1e-9, step):
                        cand = list(cur)
                        cand[which] = cur[which] + dv
                        if which in (0, 2):
                            cand[which] = float(np.clip(cand[which], -10, 130))
                        else:
                            cand[which] = float(np.clip(cand[which], -60, 80))
                        c = total(*cand)
                        if c < best[0] - 1e-9:
                            best = (c, cand[which])
                    if best[1] != cur[which]:
                        cur[which] = best[1]
                        moved = True
                if not moved:
                    break
        du, df = dir_from_angles(sg, cur[0], cur[1]), dir_from_angles(sg, cur[2], cur[3])
        res[side] = {"upper": du, "fore": df}
        diag[side] = {"upper_abduction_deg": round(cur[0], 1), "upper_flexion_deg": round(cur[1], 1),
                      "fore_abduction_deg": round(cur[2], 1), "fore_flexion_deg": round(cur[3], 1),
                      "rest_upper_abduction_deg": round(th_u, 1), "cost": round(total(*cur), 4),
                      "upper": [round(float(x), 4) for x in du], "fore": [round(float(x), 4) for x in df]}
    return res, diag


# --------------------------------------------------------------------------------------
# Skeleton-anchored ray correspondence
# --------------------------------------------------------------------------------------

def cast_radial(bvh, org, dirs, rho, grow, min_frac=0.3, facing=0.15, max_hits=8):
    """First outward-facing surface along each ray inside [min_frac*rho, rho+grow]; NaN when none."""
    out = np.full(len(org), np.nan)
    for i in range(len(org)):
        d = Vector(dirs[i])
        lo = max(min_frac * rho[i], 0.008)
        hi = rho[i] + grow
        start = Vector(org[i])
        travelled = 0.0
        for _ in range(max_hits):
            loc, nrm, idx, dist = bvh.ray_cast(start, d, hi - travelled)
            if loc is None:
                break
            travelled += dist
            if nrm.dot(d) > facing and travelled >= lo:
                out[i] = travelled
                break
            start = loc + d * 1e-5
            travelled += 1e-5
            if travelled >= hi:
                break
    return out


def estimate_shift(pos, interior, valid, u, tau, s, rho, bin_w, max_shift, sectors=8, min_sectors=6):
    """Per-bin cross-section centre shift (3-vector) from the sector-balanced mean of the radial offsets.

    If the target slice is the source slice moved by d and grown by g(angle), the radial offset is d.u + g. Averaging
    each of 8 angular sectors first and then the sectors (so rays bunched on one side do not dominate) gives d/2 when
    the growth is symmetric. Localised bulges bias it a little, which is why the arm turn derived from it is
    reported as an estimate (a one-sided biceps reads as a few degrees of elbow flexion)."""
    nb = int(pos.max() / bin_w) + 1 if len(pos) else 1
    shifts = np.full((nb, 3), np.nan)
    ref = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(tau, ref)
    bad = np.linalg.norm(e1, axis=1) < 1e-6
    e1[bad] = np.cross(tau[bad], [1.0, 0, 0])
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(tau, e1)
    perp = u - np.einsum("ij,ij->i", u, tau)[:, None] * tau
    ang = np.arctan2(np.einsum("ij,ij->i", u, e2), np.einsum("ij,ij->i", u, e1))
    sec = np.minimum(((ang + math.pi) / (2 * math.pi) * sectors).astype(int), sectors - 1)
    bidx = np.minimum((pos / bin_w).astype(int), nb - 1)
    use = valid & interior
    m = (s - rho)[:, None] * perp
    for b in range(nb):
        sel = use & (bidx == b)
        if sel.sum() < min_sectors:
            continue
        means = []
        for k in range(sectors):
            ss = sel & (sec == k)
            if ss.any():
                means.append(m[ss].mean(axis=0))
        if len(means) >= min_sectors:
            shifts[b] = 2.0 * np.mean(means, axis=0)
    ok = ~np.isnan(shifts[:, 0])
    if not ok.any():
        return np.zeros((nb, 3)), nb
    ctr = (np.arange(nb) + 0.5) * bin_w
    full = np.stack([np.interp(ctr, ctr[ok], shifts[ok, c]) for c in range(3)], axis=1)
    for _ in range(2):
        pad = np.vstack([full[:1], full, full[-1:]])
        full = 0.25 * pad[:-2] + 0.5 * pad[1:-1] + 0.25 * pad[2:]
    n = np.linalg.norm(full, axis=1)
    sc = np.minimum(1.0, max_shift / np.maximum(n, 1e-12))
    return full * sc[:, None], nb


def region_rays(P, sel, poly, bvh, grow, max_shift, passes=3, bin_w=0.025, max_disp=0.18):
    """Offsets (N,3) and validity for the vertices `sel` of one region, rays anchored on the polyline `poly`."""
    idx = np.where(sel)[0]
    c, pos, tau, clamped = nearest_on_polyline(P[idx], poly)
    vec = P[idx] - c
    rho = np.linalg.norm(vec, axis=1)
    good = rho > 0.012
    u = vec / np.maximum(rho, 1e-9)[:, None]
    delta = np.zeros((len(idx), 3))
    s = np.full(len(idx), np.nan)
    for it in range(passes):
        s = np.full(len(idx), np.nan)
        s[good] = cast_radial(bvh, (c + delta)[good], u[good], rho[good], grow)
        valid = ~np.isnan(s)
        if it == passes - 1:
            break
        sh, nb = estimate_shift(pos, ~clamped, valid, u, tau, np.nan_to_num(s), rho, bin_w, max_shift)
        ctr = (np.arange(nb) + 0.5) * bin_w
        add = np.stack([np.interp(pos, ctr, sh[:, k]) for k in range(3)], axis=1)
        delta = delta + add
        n = np.linalg.norm(delta, axis=1)
        delta *= np.minimum(1.0, max_shift / np.maximum(n, 1e-12))[:, None]
    D = delta + (np.nan_to_num(s) - rho)[:, None] * u
    valid = ~np.isnan(s) & (np.linalg.norm(D, axis=1) <= max_disp)
    return idx, D, valid, pos, delta, c


def check_arm_axes(src, dirs, tgt_bvh):
    """Depth of the posed arm bone samples inside the target relative to the source arm radius. Samples deeper than any
    arm can be mean the arm direction landed in the torso (fused or overlapping arms). MPFB's own bone line leaves the
    skin at the elbow crease, so being outside is not used as a signal."""
    _, joints = arm_transforms(src, dirs)
    bvh_s = src.body_bvh()
    out = {}
    fr = np.linspace(0.15, 0.75, 7)
    for side in ("l", "r"):
        S, E2, W2 = joints[side]
        S0, E0, W0 = src.joints(side)
        pts = np.vstack([S + fr[:, None] * (E2 - S), E2 + fr[:, None] * (W2 - E2)])
        rad = np.maximum(signed_clearance(bvh_s, np.vstack([S0 + fr[:, None] * (E0 - S0), E0 + fr[:, None] * (W0 - E0)])), 0.01)
        c = signed_clearance(tgt_bvh, pts)
        out[side] = {"deeper_than_an_arm": round(float((c > 2.4 * np.maximum(rad, 0.03)).mean()), 2),
                     "median_clearance_over_source_radius": round(float(np.median(c / np.maximum(rad, 0.03))), 2)}
    return out


def refine_arm_dirs(src, dirs, tgt_bvh, grow, max_shift, iters=4, tol_deg=0.4):
    """Correct the arm directions with the target's own cross-section centres.

    A wrong arm direction makes the target's slice centres drift away from the source bone axis in proportion to the
    distance from the joint (a rotation). That drift is fitted per bone and the bone is turned to remove it, so the
    pose error does not get baked into the rest-space key as a sheared arm. The medial-axis estimate only has to
    start the rays inside the right limb."""
    hist = []
    dirs = {s: {k: unit(v) for k, v in d.items()} for s, d in dirs.items()}
    for it in range(iters):
        xf, joints = arm_transforms(src, dirs)
        P, _ = skin_points(src, src.rest, xf)
        worst = 0.0
        new = {}
        for side in ("l", "r"):
            S, E2, W2 = joints[side]
            sel = src.in_body & ~src.protect & (src.wsum(src.side_names(side)) >= 0.5)
            idx, D, valid, pos, delta, c = region_rays(P, sel, [S, E2, W2], tgt_bvh, grow, max_shift, passes=4)
            lu, lf = np.linalg.norm(E2 - S), np.linalg.norm(W2 - E2)
            du, df = unit(E2 - S), unit(W2 - E2)
            w_u = np.zeros(3)
            m_u = valid & (pos > 0.15 * lu) & (pos < 0.9 * lu)
            if m_u.sum() >= 30:
                dl = delta[m_u] - (delta[m_u] @ du)[:, None] * du
                t = pos[m_u]
                w_u = (t[:, None] * dl).sum(axis=0) / (t ** 2).sum()
            Ru = rot_between(du, unit(du + w_u))
            w_f = np.zeros(3)
            m_f = valid & (pos > lu + 0.15 * lf) & (pos < lu + 0.75 * lf)
            if m_f.sum() >= 30:
                cv = c[m_f]
                res = delta[m_f] - ((cv - S) @ Ru.T + S - cv)
                res -= (res @ df)[:, None] * df
                t = np.linalg.norm(cv - E2, axis=1)
                w_f = (t[:, None] * res).sum(axis=0) / (t ** 2).sum()
            new[side] = {"upper": unit(du + w_u), "fore": unit(Ru @ df + w_f)}
            worst = max(worst, math.degrees(math.acos(np.clip(du @ new[side]["upper"], -1, 1))),
                        math.degrees(math.acos(np.clip(df @ new[side]["fore"], -1, 1))))
        dirs = new
        hist.append(round(worst, 2))
        if worst < tol_deg:
            break
    return dirs, hist


# --------------------------------------------------------------------------------------
# The fit
# --------------------------------------------------------------------------------------

def wrap_body(body, rig, V, F, key=KEY_DEFAULT, strength=1.0, yaw="auto", scale="auto", shift="auto", arm_dirs="auto",
              landmarks=None, max_grow=0.14, max_shift=0.04, smooth=4, neck_fade=(-0.06, 0.02), waist_fade=None,
              wrist_fade=(0.55, 0.95), protect_groups=(), debug_dir=None, estimate_only=False, max_disp=0.18,
              floater_area=0.02, refine_arms=None, smooth_mode="taubin"):
    """Add `key` to `body` so its rest shape wraps the target (V,F in world space). Returns a report dict."""
    rep = {"key": key, "vertices": len(body.data.vertices), "faces": len(body.data.polygons)}
    src = Source(body, rig, key, extra_protect=protect_groups)
    N = src.n
    V, F, crep = clean_target(np.asarray(V, float), np.asarray(F, np.int64), keep_area=floater_area)
    rep["target_cleanup"] = crep
    rep["target_raw"] = {"vertices": int(len(V)), "faces": int(len(F))}
    T, arep = align_target(src, V, yaw=yaw, scale=scale, shift=shift, landmarks=landmarks)
    rep["alignment"] = arep
    log("aligned target:", {k: v for k, v in arep.items() if k != "z_landmarks"})
    tgt_bvh = make_bvh(T, F)
    if arm_dirs == "auto":
        dirs, diag = estimate_arm_dirs(src, tgt_bvh)
        rep["arm_dirs_source"] = "auto"
    else:
        dirs = {s: {k: unit(v) for k, v in arm_dirs[s].items()} for s in arm_dirs}
        diag = {s: {"explicit": True} for s in dirs}
        rep["arm_dirs_source"] = "explicit"
    if refine_arms is None:
        refine_arms = arm_dirs == "auto"
    if refine_arms:
        dirs, hist = refine_arm_dirs(src, dirs, tgt_bvh, max_grow, max_shift)
        rep["arm_refine_max_turn_deg_per_iteration"] = hist
        for side in diag:
            diag[side].update(refined_upper=[round(float(x), 4) for x in dirs[side]["upper"]],
                              refined_fore=[round(float(x), 4) for x in dirs[side]["fore"]])
            diag[side]["refined_upper_abduction_deg"], diag[side]["refined_upper_flexion_deg"] = [round(x, 1) for x in angles_from_dir(src.side_sign(side), dirs[side]["upper"])]
            diag[side]["refined_fore_abduction_deg"], diag[side]["refined_fore_flexion_deg"] = [round(x, 1) for x in angles_from_dir(src.side_sign(side), dirs[side]["fore"])]
    rep["arm_dirs"] = diag
    axis_check = check_arm_axes(src, dirs, tgt_bvh)
    rep["arm_axis_check"] = axis_check
    log("arm directions:", json.dumps(diag))
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        write_obj(os.path.join(debug_dir, "target_aligned.obj"), T, F)
    if estimate_only:
        return rep

    xf, joints = arm_transforms(src, dirs)
    P, A = skin_points(src, src.rest, xf)
    if debug_dir:
        src.body_bvh()
        write_obj(os.path.join(debug_dir, "source_posed.obj"), P, src.rest_tris)

    # --- fade -----------------------------------------------------------------------
    wts = {n: src.wsum([n]) for n in FIT_WEIGHT}
    a_region = np.clip(sum(w * FIT_WEIGHT[n] for n, w in wts.items()), 0, 1)
    z = P[:, 2]
    zn = src.head["neck_01"][2]
    a_neck = 1.0 - smoothstep((z - (zn + neck_fade[0])) / (neck_fade[1] - neck_fade[0]))
    if waist_fade is None:
        # measured on the commander target: the old ramp (spine_01 - 4 cm .. spine_02 + 3 cm) left mean alpha 0.52 over the
        # abdominal band, which scaled the abs relief to half. The ramp now ends just above spine_01 and the fit weight
        # of spine_01 is 1.0, so the abs band is fitted fully and the ramp falls inside the belt/pelvis zone.
        waist_fade = (src.head["spine_01"][2] - 0.09, src.head["spine_01"][2] + 0.03)
    a_waist = smoothstep((z - waist_fade[0]) / (waist_fade[1] - waist_fade[0]))

    # --- regions and skeleton polylines ------------------------------------------------
    torso_w = src.wsum(["pelvis", "spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r", "neck_01"])
    arm_w = {s: src.wsum(src.side_names(s)) for s in ("l", "r")}
    tot = np.maximum(torso_w + arm_w["l"] + arm_w["r"], 1e-9)
    share = {"torso": torso_w / tot, "l": arm_w["l"] / tot, "r": arm_w["r"] / tot}
    polys = {"torso": [src.head[n] for n in ("pelvis", "spine_01", "spine_02", "spine_03", "neck_01")],
             "l": list(joints["l"]), "r": list(joints["r"])}
    a_wrist = np.ones(N)
    for s in ("l", "r"):
        S2, E2, W2 = joints[s]
        _, pos, _, _ = nearest_on_polyline(P, [S2, E2, W2])
        l1, l2 = np.linalg.norm(E2 - S2), np.linalg.norm(W2 - E2)
        f = (pos - l1) / l2
        aw = 1.0 - smoothstep((f - wrist_fade[0]) / (wrist_fade[1] - wrist_fade[0]))
        a_wrist = a_wrist - share[s] * (1.0 - aw)
    alpha = a_region * a_neck * a_waist * np.clip(a_wrist, 0, 1)
    alpha[src.protect] = 0.0
    active = alpha > 0.01
    rep["fade"] = {"waist_z": [round(float(x), 3) for x in waist_fade], "neck_z": [round(float(zn + x), 3) for x in neck_fade],
                   "wrist_f": list(wrist_fade), "active_vertices": int(active.sum()),
                   "protected_vertices": int(src.protect.sum())}

    # --- radial correspondence per region, blended by skin share -------------------------
    Draw = np.zeros((N, 3))
    wsum_valid = np.zeros(N)
    cover = {}
    for name in ("torso", "l", "r"):
        sel = active & (share[name] >= 0.1)
        if not sel.any():
            continue
        idx, D, valid, _, delta, _ = region_rays(P, sel, polys[name], tgt_bvh, max_grow, max_shift, max_disp=max_disp)
        w = share[name][idx] * valid
        Draw[idx] += D * w[:, None]
        wsum_valid[idx] += w
        cover[name] = {"rays": int(len(idx)), "valid": int(valid.sum()),
                       "mean_slice_shift_mm": round(1000 * float(np.linalg.norm(delta[valid], axis=1).mean()), 1) if valid.any() else None}
        log("region", name, cover[name])
    rep["rays"] = cover
    warns = []
    for name, c_ in cover.items():
        if c_["valid"] < 0.85 * c_["rays"]:
            warns.append("region %s: only %d of %d rays found a target surface (arms fused to the torso in the target, or "
                         "arm pose wrong); gaps were filled by diffusion. Check the debug OBJs or pass --arm-dirs." % (name, c_["valid"], c_["rays"]))
        if c_["mean_slice_shift_mm"] is not None and c_["mean_slice_shift_mm"] > 25.0:
            warns.append("region %s: mean cross-section centre shift %.0f mm; the pose or placement of the target does not "
                         "match the source (check yaw, scale, --shift, --arm-dirs)" % (name, c_["mean_slice_shift_mm"]))
    if rep.get("arm_refine_max_turn_deg_per_iteration") and rep["arm_refine_max_turn_deg_per_iteration"][-1] > 1.0:
        warns.append("arm refinement did not converge (last turn %.1f deg); pass --arm-dirs" % rep["arm_refine_max_turn_deg_per_iteration"][-1])
    if rep["alignment"].get("yaw_margin_m", 1.0) < 0.002:
        warns.append("yaw choice is nearly ambiguous (margin %.4f m); pass --yaw" % rep["alignment"]["yaw_margin_m"])
    for side, ac in rep["arm_axis_check"].items():
        if ac["deeper_than_an_arm"] > 0.15:
            warns.append("arm %s: %.0f%% of bone samples are deeper inside the target than an arm can be: the arm "
                         "direction is probably inside the torso; pass --arm-dirs" % (side, 100 * ac["deeper_than_an_arm"]))
    rep["warnings"] = warns
    for w_ in warns:
        log("WARNING", w_)
    valid = wsum_valid > 0.1
    Draw[valid] /= wsum_valid[valid][:, None]
    Draw[~valid] = 0.0
    valid &= active

    # --- spike rejection, diffusion fill, smoothing -----------------------------------
    I, J = src.EI, src.EJ
    spikes = 0
    for _ in range(2):
        vf = valid.astype(float)
        C = nb_sum(vf, I, J, N)
        S = nb_sum(Draw * vf[:, None], I, J, N)
        mean = S / np.maximum(C, 1)[:, None]
        bad = valid & (C >= 3) & (np.linalg.norm(Draw - mean, axis=1) > 0.03)
        spikes += int(bad.sum())
        valid &= ~bad
    Draw[~valid] = 0.0
    fixed = valid | ~active
    deg = np.maximum(nb_sum(np.ones(N), I, J, N), 1)
    X = Draw.copy()
    free = ~fixed
    for _ in range(400):
        X[free] = (nb_sum(X, I, J, N) / deg[:, None])[free]
    filled = int((~valid & active).sum())
    # Taubin (lambda|mu) smoothing: the plain Laplacian pass shrinks the offset field (measured: peak offset 0.171 m ->
    # 0.116 m with 4 passes, deltoid caps and abs flattened). The negative mu pass restores the low frequencies.
    for _ in range(smooth):
        X = X + 0.5 * (nb_sum(X, I, J, N) / deg[:, None] - X)
        if smooth_mode == "taubin":
            X = X - 0.53 * (nb_sum(X, I, J, N) / deg[:, None] - X)
    Dpose = X * alpha[:, None] * strength
    Dpose[src.protect] = 0.0
    rep["fit"] = {"active": int(active.sum()), "valid_rays": int((valid & active).sum()), "filled_by_diffusion": filled,
                  "spikes_rejected": spikes, "max_offset_m": float(np.linalg.norm(Dpose, axis=1).max()),
                  "mean_offset_active_m": float(np.linalg.norm(Dpose[active], axis=1).mean()) if active.any() else 0.0}

    # --- fit residual against the target (posed frame) -----------------------------------
    chk = np.where(alpha > 0.8)[0]
    if len(chk):
        sub = chk[:: max(1, len(chk) // 1500)]
        def resid(Q):
            return np.array([tgt_bvh.find_nearest(Vector(p))[3] for p in Q[sub]])
        before, after = resid(P), resid(P + Dpose)
        rep["residual_to_target_mm"] = {
            "samples": int(len(sub)),
            "before": {"mean": round(1000 * float(before.mean()), 2), "p95": round(1000 * float(np.percentile(before, 95)), 2)},
            "after": {"mean": round(1000 * float(after.mean()), 2), "p95": round(1000 * float(np.percentile(after, 95)), 2)}}
        log("residual mm", rep["residual_to_target_mm"])
    if debug_dir:
        write_obj(os.path.join(debug_dir, "source_wrapped_posed.obj"), P + Dpose, src.rest_tris)

    # --- back to rest space and into the shape key ----------------------------------------
    Drest = np.linalg.solve(A, Dpose[:, :, None])[:, :, 0]
    Drest[src.protect] = 0.0
    Dlocal = Drest @ np.linalg.inv(src.L).T
    write_key(body, key, Dlocal, src.local_mix, strength)
    rep["rig_unchanged"] = True
    rep["final_max_offset_rest_m"] = float(np.linalg.norm(Drest, axis=1).max())
    rep["_internal"] = {"Drest_world": Drest, "alpha": alpha, "Dpose": Dpose, "target_aligned": T, "target_faces": F,
                        "source_posed": P, "skin_linear": A}
    return rep


def write_key(body, key, delta_local, mix_local, value):
    """Create/replace shape key `key` with Basis + delta_local, relative to Basis. The current mix (without `key`) +
    delta_local is the wrapped shape."""
    me = body.data
    if me.shape_keys is None:
        body.shape_key_add(name="Basis", from_mix=False)
    sk = me.shape_keys
    if key in sk.key_blocks:
        body.shape_key_remove(sk.key_blocks[key])
        sk = me.shape_keys
    basis = co_array(sk.reference_key.data)
    # the delta is added to the existing mix; the mix is Basis + sum of other keys, so key = Basis + delta
    kb = body.shape_key_add(name=key, from_mix=False)
    kb.relative_key = sk.reference_key
    kb.data.foreach_set("co", np.ascontiguousarray(basis + delta_local, dtype=np.float64).ravel())
    kb.slider_min, kb.slider_max = 0.0, max(1.0, value)
    kb.value = value
    kb.mute = False
    return kb


def write_obj(path, V, F):
    with open(path, "w") as f:
        for v in V:
            f.write("v %.6f %.6f %.6f\n" % tuple(v))
        for t in F:
            f.write("f %d %d %d\n" % (t[0] + 1, t[1] + 1, t[2] + 1))


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def parse_pair(s):
    return tuple(float(x) for x in s.split(","))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="wrap_body.py")
    ap.add_argument("--target", required=True)
    ap.add_argument("--body")
    ap.add_argument("--rig")
    ap.add_argument("--key", default=KEY_DEFAULT)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--yaw", default="auto")
    ap.add_argument("--scale", default="auto")
    ap.add_argument("--shift", default="auto")
    ap.add_argument("--arm-dirs", default="auto")
    ap.add_argument("--z-landmarks")
    ap.add_argument("--max-grow", type=float, default=0.14)
    ap.add_argument("--max-shift", type=float, default=0.04)
    ap.add_argument("--smooth", type=int, default=4)
    ap.add_argument("--smooth-mode", choices=("taubin", "laplacian"), default="taubin")
    ap.add_argument("--floater-area", type=float, default=0.02)
    ap.add_argument("--neck-fade", type=parse_pair, default=(-0.06, 0.02))
    ap.add_argument("--waist-fade", type=parse_pair)
    ap.add_argument("--wrist-fade", type=parse_pair, default=(0.55, 0.95))
    ap.add_argument("--protect-groups", default="")
    ap.add_argument("--out")
    ap.add_argument("--report")
    ap.add_argument("--debug-dir")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--refine-arms", choices=("auto", "yes", "no"), default="auto")
    a = ap.parse_args(argv)
    body = find_body(a.body)
    rig = find_rig(body, a.rig)
    V, F = load_target(os.path.abspath(a.target))
    log("target %s: %d vertices, %d triangles" % (a.target, len(V), len(F)))
    arm_dirs = a.arm_dirs
    if arm_dirs != "auto":
        arm_dirs = json.load(open(arm_dirs))
    landmarks = json.load(open(a.z_landmarks)) if a.z_landmarks else None
    shift = a.shift if a.shift == "auto" else parse_pair(a.shift)
    rep = wrap_body(body, rig, V, F, key=a.key, strength=a.strength, yaw=a.yaw, scale=a.scale, shift=shift,
                    arm_dirs=arm_dirs, landmarks=landmarks, max_grow=a.max_grow, max_shift=a.max_shift,
                    smooth=a.smooth, smooth_mode=a.smooth_mode, neck_fade=a.neck_fade, waist_fade=a.waist_fade, wrist_fade=a.wrist_fade,
                    protect_groups=[g for g in a.protect_groups.split(",") if g], debug_dir=a.debug_dir,
                    estimate_only=a.estimate_only, floater_area=a.floater_area,
                    refine_arms={"auto": None, "yes": True, "no": False}[a.refine_arms])
    rep.pop("_internal", None)
    if a.report:
        os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
        with open(a.report, "w") as f:
            json.dump(rep, f, indent=1)
    print("WRAP_BODY_REPORT " + json.dumps(rep), flush=True)
    if a.out and not a.estimate_only:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out), copy=True)
        log("saved", a.out)


if bpy is not None and __name__ == "__main__":
    main()
