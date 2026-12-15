"""Headless Blender tests for wrap_body.py.

    export BLENDER_USER_RESOURCES=<blender_user_dir>
    nice -n 10 <blender> -b --python-exit-code 1 -P tools/test_wrap_body.py -- \\
        [--human <human.blend>] [--out <dir>] [--only name,name] [--skip-cli]

Source: the Commander's MPFB body (scratch/cmd_v13t/human.blend by default; opened, never saved). Targets are
synthetic and built here with known truth: the body's own surface plus a chosen offset field, posed to different
arm directions by an independent skinning routine, then moved to another scale, yaw and position with its vertices
shuffled and its triangles renumbered, so topology and frame differ from the source. Everything is written to --out
(default tmp/3d/scratch/wrap_test).

Tests: mix_matches_blender, identity, known_displacement (A-poses, plus a closest-point baseline),
invariants, fade_and_protection, waist_fade (--only waist), world_transform (translation, rotated key space), cli_glb.
Exit code 1 if any fails.
"""
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wrap_body as wb  # noqa: E402

ROOT = os.path.abspath(os.environ.get("UQM_3D_ROOT", os.path.join(HERE, "..", "..", "3d")))
BLENDER = os.path.join(ROOT, "blender", "blender")
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default


HUMAN = os.path.abspath(opt("--human", os.path.join(ROOT, "scratch", "cmd_v13t", "human.blend")))
OUT = os.path.abspath(opt("--out", os.path.join(ROOT, "scratch", "wrap_test")))
ONLY = set(opt("--only", "").split(",")) - {""}
RESULTS = []
EVIDENCE = {}
T0 = time.time()


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, detail), flush=True)


def load_human():
    bpy.ops.wm.open_mainfile(filepath=HUMAN)
    body = wb.find_body()
    return body, wb.find_rig(body)


# --------------------------------------------------------------------------------------
# Synthetic targets with known truth
# --------------------------------------------------------------------------------------

def smooth(x):
    return wb.smoothstep(x)


def truth_field(src, gscale=1.0):
    """Rest-space offset field (world units): lat/chest flare on the torso, biceps/triceps bulge on the arms.

    The torso part is defined in the body's own frame (origin and axes of body.matrix_world), so a rig object that was
    moved or turned in the scene gets the same anatomical field, rotated with it."""
    G = np.zeros((src.n, 3))
    torso_w = src.wsum(["spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r"])
    arm_w = {s: src.wsum(src.side_names(s)) for s in "lr"}
    t0, Lw = src.M[:3, 3], src.L
    loc = (src.rest - t0) @ Lw  # body-frame coordinates (Lw is a pure rotation here)
    yc = float(((src.head["spine_02"] - t0) @ Lw)[1])
    z = loc[:, 2]
    u = np.stack([loc[:, 0], loc[:, 1] - yc, np.zeros(src.n)], axis=1)
    u /= np.maximum(np.linalg.norm(u, axis=1), 1e-9)[:, None]
    bump = smooth((z - 1.15) / 0.12) * (1.0 - smooth((z - 1.5) / 0.1))
    mag = bump * (0.02 + 0.04 * u[:, 0] ** 2)
    sel = torso_w > 0.5
    G[sel] = ((mag[:, None] * u) @ Lw.T)[sel]
    for s in "lr":
        S, E, W = src.joints(s)
        c, pos, tau, _ = wb.nearest_on_polyline(src.rest, [S, E, W])
        r = src.rest - c
        rn = np.maximum(np.linalg.norm(r, axis=1), 1e-9)
        ur = r / rn[:, None]
        lu, lf = np.linalg.norm(E - S), np.linalg.norm(W - E)
        t = np.clip(pos / lu, 0, 1)
        # "-ur[:, 1]" is the arm's back-to-front direction in the body frame
        ur_loc = ur @ Lw
        g = (0.015 + 0.015 * np.sin(math.pi * t) * (0.5 + 0.5 * (-ur_loc[:, 1]))) * (1 - smooth(((pos - lu) / lf - 0.5) / 0.4))
        sel = (arm_w[s] > 0.5)
        G[sel] = (g[:, None] * ur)[sel]
    return G * gscale


def indep_pose(src, pts, dirs):
    """Posing used only to build test targets (own Rodrigues rotation and per-bone loop, not wrap_body's code)."""
    def rodrigues(a, b):
        a = a / np.linalg.norm(a)
        b = b / np.linalg.norm(b)
        ax = np.cross(a, b)
        s = np.linalg.norm(ax)
        if s < 1e-12:
            return np.eye(3)
        ax /= s
        ang = math.atan2(s, float(a @ b))
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)
    out = pts.copy()
    for s in "lr":
        S, E, W = src.joints(s)
        R1 = rodrigues(E - S, dirs[s]["upper"])
        E2 = S + R1 @ (E - S)
        R2 = rodrigues(R1 @ (W - E), dirs[s]["fore"])
        for nm in src.side_names(s):
            w = src.W[:, src.bone_ix[nm]]
            if nm.startswith("upperarm"):
                moved = S + (pts - S) @ R1.T
            else:
                moved = E2 + (pts - E) @ (R2 @ R1).T
            out += w[:, None] * (moved - pts)
    return out


def make_target(src, field, dirs, scale=0.55, yaw=90.0, shift=(0.3, -0.2, 0.7), seed=7, zup=True):
    """Target mesh (V,F) = rest body + field, posed to `dirs`, then scaled, yawed, moved, shuffled."""
    src.body_bvh()
    pts = src.rest + field
    posed = indep_pose(src, pts, dirs) if dirs else pts
    V = scale * posed @ wb.rot_z(yaw).T + np.asarray(shift)
    F = src.rest_tris.copy()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(src.n)
    inv = np.empty(src.n, np.int64)
    inv[perm] = np.arange(src.n)
    V, F = V[perm], inv[F]
    F = F[rng.permutation(len(F))]
    if not zup:  # Y-up file convention: Hunyuan/glTF
        V = V @ np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]]).T
    return V, F


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def error_stats(D, G_alpha, mask):
    """Vector error of the offsets against the truth field (informational: a surface does not fix tangential motion)."""
    e = np.linalg.norm(D - G_alpha, axis=1)[mask]
    return {"n": int(mask.sum()), "rms_mm": round(1000 * rms(e), 2), "median_mm": round(1000 * float(np.median(e)), 2),
            "p95_mm": round(1000 * float(np.percentile(e, 95)), 2), "max_mm": round(1000 * float(e.max()), 2)}


def surface_error(src, D, G_alpha, mask, debias=False):
    """Distance from wrapped vertices (rest + D) to the TRUE displaced rest surface (rest + G_alpha), in mm.

    This is the identifiable accuracy of a wrap: where the vertex lands on the true surface matters, how it slides
    along the surface does not. A vertex snapped onto the wrong limb is far from its own limb's true surface.
    debias=True first removes the mean offset error of the masked vertices: the part of the global alignment (a few mm
    of torso translation) that no surface comparison can tell apart from a real shape change."""
    src.body_bvh()
    truth = wb.make_bvh(src.rest + G_alpha, src.rest_tris)
    pts = src.rest + D
    idx = np.where(mask)[0]
    bias = (D - G_alpha)[idx].mean(axis=0)
    if debias:
        pts = pts - bias
    d = np.array([truth.find_nearest(wb.Vector(pts[i]))[3] for i in idx])
    out = {"n": int(mask.sum()), "mean_mm": round(1000 * float(d.mean()), 2), "median_mm": round(1000 * float(np.median(d)), 2),
           "p95_mm": round(1000 * float(np.percentile(d, 95)), 2), "max_mm": round(1000 * float(d.max()), 2)}
    if not debias:
        out["mean_offset_error_mm"] = [round(1000 * float(x), 1) for x in bias]
    return out


def snapshot(body, rig):
    me = body.data
    uv = {l.name: np.array([d.uv[:] for d in l.data]) for l in me.uv_layers}
    keys = {k.name: wb.co_array(k.data) for k in me.shape_keys.key_blocks}
    poly = [tuple(p.vertices) for p in me.polygons]
    groups = [(g.index, g.name) for g in body.vertex_groups]
    wts = {}
    for v in me.vertices:
        wts[v.index] = tuple(sorted((g.group, round(g.weight, 6)) for g in v.groups))
    bones = {b.name: (tuple(b.head_local), tuple(b.tail_local), b.parent.name if b.parent else None) for b in rig.data.bones}
    return {"nv": len(me.vertices), "ne": len(me.edges), "nf": len(me.polygons), "uv": uv, "keys": keys, "poly": poly,
            "groups": groups, "wts": wts, "bones": bones, "mesh_co": wb.co_array(me.vertices)}


# --------------------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------------------

def test_mix_matches_blender():
    body, rig = load_human()
    mine = wb.rest_mix_local(body)
    k = body.shape_key_add(name="_chk", from_mix=True)
    ref = wb.co_array(k.data)
    body.shape_key_remove(k)
    err = float(np.abs(mine - ref).max())
    check("mix_matches_blender", err < 1e-6, "max |numpy mix - Blender from_mix| = %.2e m over %d vertices" % (err, len(mine)))


def run_wrap(body, rig, V, F, **kw):
    t = time.time()
    kw.setdefault("floater_area", 0.0)  # the body-only test meshes have legs as separate small components
    rep = wb.wrap_body(body, rig, V, F, **kw)
    rep["wall_s"] = round(time.time() - t, 1)
    return rep


def test_identity():
    body, rig = load_human()
    src = wb.Source(body, rig, wb.KEY_DEFAULT)
    V, F = make_target(src, np.zeros((src.n, 3)), None, scale=0.55, yaw=90.0)
    rep = run_wrap(body, rig, V, F)
    D = rep["_internal"]["Drest_world"]
    alpha = rep["_internal"]["alpha"]
    mask = alpha > 0.5
    mag = np.linalg.norm(D, axis=1)
    st = {"active_n": int(mask.sum()), "mean_mm": round(1000 * float(mag[mask].mean()), 2),
          "p95_mm": round(1000 * float(np.percentile(mag[mask], 95)), 2), "max_mm": round(1000 * float(mag.max()), 2)}
    EVIDENCE["identity"] = {"offset_stats": st, "alignment": rep["alignment"], "arm_dirs": rep["arm_dirs"],
                            "residual_to_target_mm": rep.get("residual_to_target_mm")}
    check("identity_alignment_recovered", abs(rep["alignment"]["yaw_deg"] - 270.0) < 1e-6 and abs(rep["alignment"]["scale"] - 1 / 0.55) < 0.01,
          "yaw %s scale %.4f (expected 270, %.4f)" % (rep["alignment"]["yaw_deg"], rep["alignment"]["scale"], 1 / 0.55))
    for s in "lr":
        d = rep["arm_dirs"][s]
        fa = final_angles(d)
        check("identity_arm_dirs_%s" % s, abs(fa[0] - d["rest_upper_abduction_deg"]) < 3.0,
              "estimated upper abduction %.1f vs rest %.1f" % (fa[0], d["rest_upper_abduction_deg"]))
    check("identity_offsets_small", st["mean_mm"] < 3.0 and st["p95_mm"] < 12.0, json.dumps(st))


def final_angles(d):
    """(upper abd, upper flex, fore abd, fore flex) after refinement when present."""
    p = "refined_" if "refined_upper_abduction_deg" in d else ""
    return (d[p + "upper_abduction_deg"], d[p + "upper_flexion_deg"], d[p + "fore_abduction_deg"], d[p + "fore_flexion_deg"])


def pose_dirs(src, up_abd, up_flex, fo_abd, fo_flex):
    return {s: {"upper": wb.dir_from_angles(src.side_sign(s), up_abd, up_flex),
                "fore": wb.dir_from_angles(src.side_sign(s), fo_abd, fo_flex)} for s in "lr"}


def closest_point_offsets(rep):
    """Baseline: closest-point shrinkwrap of the posed source onto the aligned target (same alignment and arm pose as the
    tool computed), faded and un-posed exactly as the tool does."""
    I = rep["_internal"]
    bvh = wb.make_bvh(I["target_aligned"], I["target_faces"])
    P = I["source_posed"]
    near = np.array([bvh.find_nearest(wb.Vector(p))[0] for p in P])
    D = np.linalg.solve(I["skin_linear"], ((near - P) * I["alpha"][:, None])[:, :, None])[:, :, 0]
    return D


CASES = (  # tag, target upper (abduction, flexion), forearm (abduction, flexion), offset field scale, asserted
    ("a38", (38.0, 0.0), (42.0, 20.0), 1.0, True),
    ("a22_close", (22.0, 4.0), (26.0, 25.0), 1.0, True),
    ("a30_bulky", (30.0, 3.0), (33.0, 20.0), 1.4, True),
    # stress: 7 cm arm radius at 15 degrees overlaps the flank; recorded as a known limitation, not asserted
    ("a15_stress", (15.0, 3.0), (18.0, 20.0), 1.7, False),
)


def test_known_displacement(cases=CASES):
    keep = None
    for tag, up, fo, gs, asserted in cases:
        body, rig = load_human()
        src = wb.Source(body, rig, wb.KEY_DEFAULT)
        G = truth_field(src, gs)
        dirs = pose_dirs(src, up[0], up[1], fo[0], fo[1])
        scale, yaw, shift = 0.55, 90.0, (0.3, -0.2, 0.7)
        V, F = make_target(src, G, dirs, scale=scale, yaw=yaw, shift=shift)
        rep = run_wrap(body, rig, V, F, smooth=4)
        D = rep["_internal"]["Drest_world"]
        alpha = rep["_internal"]["alpha"]
        Ga = G * alpha[:, None]
        torso_w = src.wsum(["spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r"])
        arm_w = src.wsum(src.side_names("l")) + src.wsum(src.side_names("r"))
        m_t = (alpha > 0.9) & (torso_w > 0.8)
        m_a = (alpha > 0.9) & (arm_w > 0.8)
        zeros = np.zeros_like(D)
        naive = closest_point_offsets(rep)
        res = {}
        for part, m in (("torso", m_t), ("arms", m_a)):
            res[part] = {"wrap": surface_error(src, D, Ga, m), "wrap_debiased": surface_error(src, D, Ga, m, debias=True),
                         "no_fit": surface_error(src, zeros, Ga, m), "closest_point_same_alignment": surface_error(src, naive, Ga, m),
                         "vector_error_vs_truth_field": error_stats(D, Ga, m)}
        # the same fit with the true arm directions given, to separate the arm-pose estimate from the correspondence
        rep_x = run_wrap(*load_human(), V, F, smooth=4, arm_dirs={s: {k: list(v) for k, v in dirs[s].items()} for s in dirs})
        Dx = rep_x["_internal"]["Drest_world"]
        res["explicit_true_dirs"] = {"torso": surface_error(src, Dx, Ga, m_t), "arms": surface_error(src, Dx, Ga, m_a)}
        EVIDENCE["known_" + tag] = {"surface_error": res, "target_dirs_deg": {"upper": up, "fore": fo}, "offset_field_scale": gs,
                                    "estimated": rep["arm_dirs"], "alignment": rep["alignment"], "fit": rep["fit"],
                                    "rays": rep["rays"], "residual_to_target_mm": rep["residual_to_target_mm"],
                                    "refine_turn_deg": rep.get("arm_refine_max_turn_deg_per_iteration"), "arm_axis_check": rep["arm_axis_check"],
                                    "warnings": rep["warnings"], "wall_s": rep["wall_s"]}
        if not asserted:
            print("INFO known_%s (stress, not asserted): arms mean %.1f mm / p95 %.1f mm to the true surface vs closest-point %.1f mm; "
                  "estimated upper %s vs true %s; warnings %s" % (tag, res["arms"]["wrap"]["mean_mm"], res["arms"]["wrap"]["p95_mm"],
                                                                   res["arms"]["closest_point_same_alignment"]["mean_mm"],
                                                                   final_angles(rep["arm_dirs"]["l"])[:2], up, rep["warnings"]), flush=True)
            continue
        check("known_%s_alignment" % tag, abs(rep["alignment"]["yaw_deg"] - 270.0) < 1e-6 and abs(rep["alignment"]["scale"] - 1 / scale) < 0.01,
              "yaw %s scale %.4f" % (rep["alignment"]["yaw_deg"], rep["alignment"]["scale"]))
        for s in "lr":
            fa = final_angles(rep["arm_dirs"][s])
            raw = rep["arm_dirs"][s]
            ok = abs(fa[0] - up[0]) < 4.0 and abs(fa[1] - up[1]) < 10.0 and abs(fa[2] - fo[0]) < 6.0 and abs(fa[3] - fo[1]) < 12.0
            check("known_%s_arm_directions_%s" % (tag, s), ok, "upper abd/flex %.1f/%.1f vs true %.1f/%.1f; fore %.1f/%.1f vs true %.1f/%.1f (medial-axis start %.1f/%.1f)" % (
                fa[0], fa[1], up[0], up[1], fa[2], fa[3], fo[0], fo[1], raw["upper_abduction_deg"], raw["upper_flexion_deg"]))
        for part in ("torso", "arms"):
            w, wd, z = res[part]["wrap"], res[part]["wrap_debiased"], res[part]["no_fit"]
            bias = np.linalg.norm(res[part]["wrap"]["mean_offset_error_mm"])
            lim = (4.0, 10.0) if part == "torso" else (5.0, 14.0)
            check("known_%s_%s_surface" % (tag, part), w["mean_mm"] < 8.0 and wd["mean_mm"] < lim[0] and wd["p95_mm"] < lim[1] and bias < 10.0,
                  "to the true surface: mean %.1f mm (p95 %.1f); after removing the %.1f mm mean alignment offset: mean %.1f mm (p95 %.1f); no fit: mean %.1f mm" % (
                      w["mean_mm"], w["p95_mm"], bias, wd["mean_mm"], wd["p95_mm"], z["mean_mm"]))
        w, n = res["arms"]["wrap"], res["arms"]["closest_point_same_alignment"]
        check("known_%s_not_worse_than_closest_point_on_arms" % tag, w["mean_mm"] <= n["mean_mm"] + 0.5,
              "arm mean distance to the true surface: wrap %.1f mm (p95 %.1f) vs closest-point %.1f mm (p95 %.1f), same alignment and arm pose" % (
                  w["mean_mm"], w["p95_mm"], n["mean_mm"], n["p95_mm"]))
        if tag == "a38":
            keep = (body, rig, src, G, dirs, V, F, rep)
    return keep


def test_invariants_and_fade(state):
    body, rig, src, G, dirs, V, F, rep = state
    # reload a pristine copy for the snapshot, then wrap again on it (the in-memory body above already has the key)
    body0, rig0 = load_human()
    snap = snapshot(body0, rig0)
    rep2 = run_wrap(body0, rig0, V, F)
    after = snapshot(body0, rig0)
    me = body0.data
    check("invariant_counts", (after["nv"], after["ne"], after["nf"]) == (snap["nv"], snap["ne"], snap["nf"]),
          "verts %d edges %d faces %d unchanged" % (after["nv"], after["ne"], after["nf"]))
    check("invariant_face_topology", all(a == b for a, b in zip(after["poly"], snap["poly"])), "polygon vertex indices equal")
    check("invariant_uv", all(np.array_equal(after["uv"][k], snap["uv"][k]) for k in snap["uv"]) and set(after["uv"]) == set(snap["uv"]),
          "uv layers %s identical" % list(snap["uv"]))
    check("invariant_groups_weights", after["groups"] == snap["groups"] and after["wts"] == snap["wts"],
          "%d vertex groups, weights of %d vertices identical" % (len(snap["groups"]), len(snap["wts"])))
    other = [k for k in snap["keys"]]
    check("invariant_other_keys", all(np.array_equal(after["keys"][k], snap["keys"][k]) for k in other),
          "%d existing shape keys (Basis, $md macro, fit, face) bit-identical" % len(other))
    check("invariant_mesh_coords", np.array_equal(after["mesh_co"], snap["mesh_co"]), "mesh.vertices coordinates equal")
    check("invariant_rig", after["bones"] == snap["bones"], "%d bones: heads, tails, parents identical" % len(snap["bones"]))
    kb = me.shape_keys.key_blocks
    k = kb[wb.KEY_DEFAULT]
    check("key_semantics", k.relative_key.name == "Basis" and k.value == 1.0 and not k.mute and len(k.data) == after["nv"] and
          me.shape_keys.reference_key.name == "Basis", "name %s relative %s value %.1f" % (k.name, k.relative_key.name, k.value))
    delta = wb.co_array(k.data) - after["keys"]["Basis"]
    src0 = wb.Source(body0, rig0, wb.KEY_DEFAULT)
    prot_max = float(np.abs(delta[src0.protect]).max())
    check("protected_vertices_exact_zero", prot_max == 0.0, "%d protected vertices (helpers, joint cubes, head parts), max |delta| = %.1e" % (int(src0.protect.sum()), prot_max))
    gj = [g.index for g in body0.vertex_groups if g.name.startswith("joint-") or g.name in ("JointCubes", "HelperGeometry")]
    jmask = np.zeros(src0.n, bool)
    for v in me.vertices:
        if any(g.group in gj for g in v.groups):
            jmask[v.index] = True
    check("rig_joint_vertices_unmoved", float(np.abs(delta[jmask]).max()) == 0.0, "%d joint/helper vertices (the source of MPFB rig placement) have zero delta" % int(jmask.sum()))
    # Blender's own mix with the key on equals the mix without it plus the delta
    on = wb.rest_mix_local(body0)
    off = wb.rest_mix_local(body0, exclude=wb.KEY_DEFAULT)
    kk = body0.shape_key_add(name="_chk", from_mix=True)
    bl = wb.co_array(kk.data)
    body0.shape_key_remove(kk)
    check("key_adds_to_mix", float(np.abs(bl - off - delta).max()) < 1e-6 and float(np.abs(on - bl).max()) < 1e-6,
          "Blender from_mix - mix without key == key - Basis (max err %.1e m)" % float(np.abs(bl - off - delta).max()))
    # re-running replaces the key (no duplicate) and reproduces it
    n_before = len(kb)
    first = wb.co_array(k.data).copy()
    wb.wrap_body(body0, rig0, V, F, floater_area=0.0)
    again = wb.co_array(body0.data.shape_keys.key_blocks[wb.KEY_DEFAULT].data)
    check("rerun_replaces_key", len(body0.data.shape_keys.key_blocks) == n_before and float(np.abs(again - first).max()) < 1e-9,
          "%d keys before and after a second run, max change %.1e m" % (n_before, float(np.abs(again - first).max())))
    # fades
    alpha = rep2["_internal"]["alpha"]
    mag = np.linalg.norm(delta, axis=1)
    z = src0.rest[:, 2]
    zn = src0.head["neck_01"][2]
    head = src0.in_body & (z > zn + 0.03)
    legs = src0.in_body & (z < src0.head["pelvis"][2] - 0.1)
    hand = src0.in_body & ((src0.wsum(["hand_l", "hand_r"]) + src0.wsum([f"{f}_{i:02d}_{s}" for f in wb.FINGERS for i in (1, 2, 3) for s in "lr"])) > 0.9)
    check("fade_head_neck", float(mag[head].max()) == 0.0, "%d vertices above neck_01.head.z+0.03 m: max |delta| %.1e" % (int(head.sum()), float(mag[head].max())))
    check("fade_below_waist", float(mag[legs].max()) == 0.0, "%d vertices below the hip line: max |delta| %.1e" % (int(legs.sum()), float(mag[legs].max())))
    check("fade_hands_wrists", float(mag[hand].max()) < 1e-6, "%d hand/finger vertices: max |delta| %.1e m" % (int(hand.sum()), float(mag[hand].max())))
    # forearm: fitted at mid-forearm, faded to ~0 at the wrist
    fa = []
    for s in "lr":
        S, E, W = src0.joints(s)
        _, pos, _, _ = wb.nearest_on_polyline(src0.rest, [S, E, W])
        l1, l2 = np.linalg.norm(E - S), np.linalg.norm(W - E)
        f = (pos - l1) / l2
        w = src0.wsum([f"lowerarm_{s}"]) > 0.9
        mid = w & (f > 0.2) & (f < 0.5)
        near = w & (f > 0.93) & (f < 1.05)
        fa.append((float(mag[mid].mean()), float(mag[near].mean()) if near.any() else 0.0))
    check("fade_wrist_ramp", all(m > 0.004 and n < 0.15 * m for m, n in fa),
          "mean |delta| mid-forearm vs wrist (mm): " + ", ".join("%.1f -> %.2f" % (1000 * m, 1000 * n) for m, n in fa))
    EVIDENCE["fades"] = {"forearm_mid_vs_wrist_mm": [[round(1000 * a, 2), round(1000 * b, 2)] for a, b in fa]}
    return body0, rig0


def test_waist_fade():
    """Waist fade measured against a truth whose size is the same at every height.

    The truth field here is a 20 mm radial inflation of the whole torso with a plateau from below the waist to above
    the chest, so the wrapped offset in a height band can only change with height through the fade. (An earlier version
    of this test used the lat/chest field of the other tests, which itself grows from 0 at z=1.15 m to full size at
    1.27 m, so its band means rose with the truth and said nothing about the fade.)"""
    body, rig = load_human()
    src = wb.Source(body, rig, wb.KEY_DEFAULT)
    amp = 0.02
    torso_w = src.wsum(["pelvis", "spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r"])
    yc = float(src.head["spine_02"][1])
    z = src.rest[:, 2]
    u = np.stack([src.rest[:, 0], src.rest[:, 1] - yc, np.zeros(src.n)], axis=1)
    u /= np.maximum(np.linalg.norm(u, axis=1), 1e-9)[:, None]
    plateau = smooth((z - 0.9) / 0.05) * (1.0 - smooth((z - 1.45) / 0.05))
    G = np.zeros((src.n, 3))
    sel = torso_w > 0.5
    G[sel] = (amp * plateau[:, None] * u)[sel]
    dirs = pose_dirs(src, 38.0, 0.0, 42.0, 20.0)
    V, F = make_target(src, G, dirs)
    # explicit ramp: the test measures the fade mechanism, independent of the per-character default ramp
    rep = run_wrap(body, rig, V, F, smooth=4, waist_fade=(src.head["spine_01"][2] - 0.04, src.head["spine_02"][2] + 0.03))
    delta = np.linalg.norm(rep["_internal"]["Drest_world"], axis=1)
    z0, z1 = rep["fade"]["waist_z"]
    trunk = src.in_body & (src.wsum(["pelvis", "spine_01", "spine_02", "spine_03"]) > 0.5) & (np.abs(src.rest[:, 0]) < 0.3)
    levels = [1.02, 1.06, 1.10, 1.14, 1.18, 1.22]
    bands = [trunk & (z >= a) & (z < a + 0.04) for a in levels]
    cnt = [int(b.sum()) for b in bands]
    ratio = [float(delta[b].mean() / amp) for b in bands]  # wrapped offset relative to the truth size
    EVIDENCE["waist_fade"] = {"bands_z": levels, "vertex_counts": cnt, "offset_over_truth": [round(r, 3) for r in ratio],
                              "fade_z": [z0, z1]}
    below = [r for a, r in zip(levels, ratio) if a + 0.04 <= z0 + 0.01]
    above = [r for a, r in zip(levels, ratio) if a >= z1 + 0.02]
    rises = all(b >= a - 0.05 for a, b in zip(ratio, ratio[1:]))
    # the offset can reach at most the fade value plus the fit's own accuracy (about a third of the 20 mm truth at the torso)
    capped = all(r <= float(smooth((z[b] - z0) / (z1 - z0)).mean()) + 0.3 for b, r in zip(bands, ratio))
    ok = capped and min(cnt) >= 20 and rises and below and max(below) < 0.02 and above and min(above) > 0.5 and ratio[0] < ratio[2] < ratio[-1]
    check("fade_waist_ramp", ok,
          "wrapped offset / 20 mm truth in 4 cm bands from z=" + "/".join("%.2f" % a for a in levels) + ": " + "/".join("%.2f" % r for r in ratio) +
          " (vertices %s; fade is 0 below z=%.3f and 1 above z=%.3f)" % ("/".join(map(str, cnt)), z0, z1))


def surface_checks(tag, src, D, Ga, alpha):
    """Same surface-accuracy criteria as the known-displacement cases (torso and arms)."""
    torso_w = src.wsum(["spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r"])
    arm_w = src.wsum(src.side_names("l")) + src.wsum(src.side_names("r"))
    out = {}
    for part, m, lim in (("torso", (alpha > 0.9) & (torso_w > 0.8), (4.0, 10.0)), ("arms", (alpha > 0.9) & (arm_w > 0.8), (5.0, 14.0))):
        w, wd = surface_error(src, D, Ga, m), surface_error(src, D, Ga, m, debias=True)
        bias = float(np.linalg.norm(w["mean_offset_error_mm"]))
        out[part] = {"wrap": w, "wrap_debiased": wd}
        check("%s_%s_surface" % (tag, part), w["mean_mm"] < 8.0 and wd["mean_mm"] < lim[0] and wd["p95_mm"] < lim[1] and bias < 10.0,
              "to the true surface: mean %.1f mm (p95 %.1f); after removing the %.1f mm mean alignment offset: mean %.1f mm (p95 %.1f)" % (
                  w["mean_mm"], w["p95_mm"], bias, wd["mean_mm"], wd["p95_mm"]))
    return out


def test_world_transform(state):
    """The body object may sit anywhere in the scene and be turned.

    Translation: the whole fit (alignment, side choice, arm search, fade, key) must give the same offsets as at the
    origin, and reach the same accuracy against the known truth. Rotation: the offsets go into the key in the body's LOCAL
    coordinates, so they must equal Blender's own local/world mapping. Accuracy under a rotation off the world axes is
    reported, not asserted: the automatic placement (yaw in 90 degree steps, bounding-box torso centre) is documented as
    needing an axis-aligned body (see the usage note)."""
    base_rep = state[7]
    D0 = base_rep["_internal"]["Drest_world"]
    body, rig = load_human()
    rig.location = (1.5, -2.0, 0.25)
    bpy.context.view_layer.update()
    src = wb.Source(body, rig, wb.KEY_DEFAULT)
    check("world_transform_setup", float(np.abs(src.M[:3, 3]).max()) > 1.0, "body.matrix_world translation %s" % np.round(src.M[:3, 3], 2))
    G = truth_field(src, 1.0)
    dirs = pose_dirs(src, 38.0, 0.0, 42.0, 20.0)
    V, F = make_target(src, G, dirs, scale=0.55, yaw=90.0, shift=(0.3, -0.2, 0.7))
    rep = run_wrap(body, rig, V, F, smooth=4)
    D = rep["_internal"]["Drest_world"]
    alpha = rep["_internal"]["alpha"]
    check("world_translated_alignment", abs(rep["alignment"]["yaw_deg"] - 270.0) < 1e-6 and abs(rep["alignment"]["scale"] - 1 / 0.55) < 0.01,
          "yaw %s scale %.4f" % (rep["alignment"]["yaw_deg"], rep["alignment"]["scale"]))
    res = surface_checks("world_translated", src, D, G * alpha[:, None], alpha)
    diff = np.linalg.norm(D - D0, axis=1)
    check("world_translated_same_as_origin", float(np.sqrt(np.mean(diff ** 2))) < 0.0005 and float(diff.max()) < 0.003,
          "offsets with the rig moved by (1.5, -2.0, 0.25) m vs at the origin: rms difference %.3f mm, max %.3f mm" % (1000 * float(np.sqrt(np.mean(diff ** 2))), 1000 * float(diff.max())))
    EVIDENCE["world_translated"] = {"surface_error": res, "rms_diff_to_origin_mm": round(1000 * float(np.sqrt(np.mean(diff ** 2))), 4),
                                    "max_diff_to_origin_mm": round(1000 * float(diff.max()), 4)}
    # rotated and moved rig: the key must hold the offsets in local coordinates
    body, rig = load_human()
    rig.location = (1.5, -2.0, 0.25)
    rig.rotation_euler = (0, 0, math.radians(12.0))
    bpy.context.view_layer.update()
    srcr = wb.Source(body, rig, wb.KEY_DEFAULT)
    check("world_rotated_setup", abs(srcr.L[0, 1]) > 0.2 and abs(srcr.L[0, 0] - math.cos(math.radians(12.0))) < 1e-6,
          "body.matrix_world linear part rotates x by %.1f degrees" % math.degrees(math.atan2(srcr.L[1, 0], srcr.L[0, 0])))
    Gr = truth_field(srcr, 1.0)
    Vr, Fr = make_target(srcr, Gr, pose_dirs(srcr, 38.0, 0.0, 42.0, 20.0), scale=0.55, yaw=90.0, shift=(0.3, -0.2, 0.7))
    repr_ = run_wrap(body, rig, Vr, Fr, smooth=4)
    Dr = repr_["_internal"]["Drest_world"]
    ar = repr_["_internal"]["alpha"]
    kb = body.data.shape_keys.key_blocks[wb.KEY_DEFAULT]
    delta_local = wb.co_array(kb.data) - wb.co_array(body.data.shape_keys.reference_key.data)
    from_bpy = np.array([(body.matrix_world.to_3x3() @ wb.Vector(d))[:] for d in delta_local[::37]])
    err = float(np.abs(from_bpy - Dr[::37]).max())
    check("world_transform_key_local_space", err < 1e-6 and float(np.abs(delta_local).max()) > 0.005,
          "Blender matrix_world applied to the local delta equals the world delta (max err %.1e m, largest local offset %.1f mm)" % (err, 1000 * float(np.abs(delta_local).max())))
    st = surface_error(srcr, Dr, Gr * ar[:, None], ar > 0.9)
    print("INFO world_rotated_12deg (accuracy reported, not asserted): mean distance to the true surface %.1f mm (p95 %.1f); mean offset error %s mm; warnings %d" % (
        st["mean_mm"], st["p95_mm"], st["mean_offset_error_mm"], len(repr_["warnings"])), flush=True)
    EVIDENCE["world_rotated_12deg_not_asserted"] = {"surface_error": st, "warnings": repr_["warnings"], "key_local_to_world_err_m": err}


def test_cli_glb(state):
    body, rig, src, G, dirs, V, F, rep = state
    os.makedirs(OUT, exist_ok=True)
    glb = os.path.join(OUT, "synthetic_target.glb")
    # export the target as a glb; the exporter writes glTF Y-up, the importer in wrap_body.load_target converts back to Z-up
    me = bpy.data.meshes.new("synthetic_target")
    me.from_pydata([tuple(v) for v in V], [], [tuple(t) for t in F])
    ob = bpy.data.objects.new("synthetic_target", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True, export_apply=False, export_materials="NONE")
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.meshes.remove(me)
    out_blend = os.path.join(OUT, "wrapped_cli.blend")
    report = os.path.join(OUT, "wrapped_cli_report.json")
    env = dict(os.environ, BLENDER_USER_RESOURCES=os.path.join(ROOT, "blender_user"))
    cmd = ["nice", "-n", "10", BLENDER, "-b", HUMAN, "--python-exit-code", "1", "-P", os.path.join(HERE, "wrap_body.py"), "--",
           "--target", glb, "--out", out_blend, "--report", report, "--debug-dir", os.path.join(OUT, "cli_debug")]
    t = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=ROOT)
    open(os.path.join(OUT, "wrapped_cli.log"), "w").write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    check("cli_exit_code", r.returncode == 0 and os.path.exists(out_blend) and os.path.exists(report), "exit %d, saved %s (%.0f s wall incl. Blender start)" % (r.returncode, os.path.basename(out_blend), time.time() - t))
    if r.returncode != 0:
        return
    rep_cli = json.load(open(report))
    EVIDENCE["cli"] = {k: rep_cli[k] for k in ("alignment", "arm_dirs", "fit", "residual_to_target_mm", "target_raw", "target_cleanup")}
    check("cli_alignment_glb_yup", abs(rep_cli["alignment"]["yaw_deg"] - 270.0) < 1e-6 and abs(rep_cli["alignment"]["scale"] - 1 / 0.55) < 0.01,
          "after GLB round trip: yaw %s scale %.4f" % (rep_cli["alignment"]["yaw_deg"], rep_cli["alignment"]["scale"]))
    bpy.ops.wm.open_mainfile(filepath=out_blend)
    b2 = wb.find_body()
    sk = b2.data.shape_keys.key_blocks
    check("cli_saved_key", wb.KEY_DEFAULT in sk and len(b2.data.vertices) == 19158 and len(b2.data.polygons) == 18486,
          "saved scene has %s, %d vertices, %d faces" % (wb.KEY_DEFAULT, len(b2.data.vertices), len(b2.data.polygons)))
    # the original human.blend must be untouched: it must not have the key
    bpy.ops.wm.open_mainfile(filepath=HUMAN)
    check("cli_source_blend_untouched", wb.KEY_DEFAULT not in wb.find_body().data.shape_keys.key_blocks, "%s has no %s" % (os.path.basename(HUMAN), wb.KEY_DEFAULT))


def main():
    os.makedirs(OUT, exist_ok=True)
    want = lambda n: not ONLY or n in ONLY
    state = None
    if want("mix"):
        test_mix_matches_blender()
    if want("identity"):
        test_identity()
    if want("known"):
        state = test_known_displacement()
    elif want("invariants") or want("cli") or want("world"):
        state = test_known_displacement(CASES[:1])
    if want("invariants"):
        test_invariants_and_fade(state)
    if want("waist"):
        test_waist_fade()
    if want("world"):
        test_world_transform(state)
    if want("cli") and "--skip-cli" not in args:
        test_cli_glb(state)
    json.dump(EVIDENCE, open(os.path.join(OUT, "evidence.json"), "w"), indent=1)
    fails = [r for r in RESULTS if not r[1]]
    print("SUMMARY: %d passed, %d failed (%.0f s)" % (len(RESULTS) - len(fails), len(fails), time.time() - T0), flush=True)
    for n, ok, d in fails:
        print("  FAILED", n, d)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
