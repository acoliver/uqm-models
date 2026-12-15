"""Joint-based posing for MPFB "game_engine" rigs inside Blender (headless).

A pose is built the way animators build one: orient the trunk, put hands and feet on contact points with two-bone IK,
let a pole target decide which way each elbow or knee points, keep every hinge inside its anatomical range, then bake
the solved rotations back into plain bone transforms so exports and later scripts see an ordinary FK pose.
pose_check.py tests the result for interpenetration.

Axis conventions of the game_engine rig were measured by rotating each bone 30 degrees about its local axes
(see research/humanoid_posing.md and the uqm-comm-remaster skill):
    elbow (lowerarm_*) and knee (calf_*): local +X is flexion; Y is the long axis (twist).
    The rest pose already bends the elbow 38 degrees and the knee about 2 degrees.
    forearm and hand: local +Z points out of the palm side.
    clavicle_*: local +X moves the shoulder forward.
    spine_*, neck_01: local +X bends forward, local Z bends sideways.
"""
import math

import bpy
from mathutils import Matrix, Vector

# Anatomical hinge ranges (AAOS normal range of motion) expressed relative to the rig's rest pose, in degrees.
HINGES = {
    "lowerarm": (-38.0, 112.0),  # elbow: 0..150 flexion, rest is 38
    "calf": (-2.0, 133.0),       # knee: 0..135 flexion, rest is about 2
}


def update():
    bpy.context.view_layer.update()


def reset(rig):
    for pb in rig.pose.bones:
        pb.matrix_basis.identity()
        for c in list(pb.constraints):
            pb.constraints.remove(c)
    update()


def set_hinge_limits(rig):
    """IK limits on elbows and knees: one flexion axis inside its range, no sideways bend, no twist from IK."""
    for side in ("l", "r"):
        for base, (lo, hi) in HINGES.items():
            pb = rig.pose.bones.get(f"{base}_{side}")
            if pb is None:
                continue
            pb.use_ik_limit_x = True
            pb.ik_min_x, pb.ik_max_x = math.radians(lo), math.radians(hi)
            pb.lock_ik_y = True
            pb.lock_ik_z = True


def world_to_arm(rig, v, point=True):
    m = rig.matrix_world.inverted()
    return m @ Vector(v) if point else (m.to_3x3() @ Vector(v))


def arm_to_world(rig, v, point=True):
    return rig.matrix_world @ Vector(v) if point else (rig.matrix_world.to_3x3() @ Vector(v))


def bone_world(rig, name, end="head"):
    pb = rig.pose.bones[name]
    return rig.matrix_world @ (pb.head if end == "head" else pb.tail)


def local_rotate(rig, name, axis, deg):
    """Rotate a pose bone about one of its own local axes ('X', 'Y', 'Z') by deg, on top of its current pose."""
    pb = rig.pose.bones[name]
    pb.matrix_basis = pb.matrix_basis @ Matrix.Rotation(math.radians(deg), 4, axis)
    update()


def hinge_angle(rig, name):
    """Current flexion of a hinge bone (elbow/knee) relative to its rest pose, in degrees about local X."""
    pb = rig.pose.bones[name]
    return math.degrees(pb.matrix_basis.to_euler("XYZ").x)


def _empty(name, loc):
    e = bpy.data.objects.get(name) or bpy.data.objects.new(name, None)
    if e.name not in bpy.context.scene.collection.objects:
        bpy.context.scene.collection.objects.link(e)
    e.location = Vector(loc)
    return e


def _bake(rig, names):
    """Freeze the constraint-evaluated pose of `names` (parents first) into matrix_basis and drop constraints."""
    update()
    mats = {n: rig.pose.bones[n].matrix.copy() for n in names}
    for n in names:
        for c in list(rig.pose.bones[n].constraints):
            rig.pose.bones[n].constraints.remove(c)
    for n in names:  # parent-first order is the caller's responsibility
        rig.pose.bones[n].matrix = mats[n]
        update()


def solve_limb(rig, tip, target_w, pole_w, chain=2):
    """Two-bone IK: put the tail of `tip` (wrist or ankle) at target_w with the middle joint pointing toward pole_w.
    Tries the four pole angles and keeps the one whose middle joint ends nearest the pole side, then bakes.
    Returns (reach_error_m, hinge_deg)."""
    pb = rig.pose.bones[tip]
    names = [pb.name]
    p = pb.parent
    for _ in range(chain - 1):
        names.insert(0, p.name)
        p = p.parent
    tgt = _empty(f"ik_target_{tip}", target_w)
    pole = _empty(f"ik_pole_{tip}", pole_w)
    saved = {n: rig.pose.bones[n].matrix_basis.copy() for n in names}
    best = None
    for ang in (-90.0, 0.0, 90.0, 180.0):
        for n in names:
            rig.pose.bones[n].matrix_basis = saved[n].copy()
        c = pb.constraints.new("IK")
        c.target, c.pole_target, c.chain_count = tgt, pole, chain
        c.pole_angle = math.radians(ang)
        c.use_tail = True
        update()
        mid = bone_world(rig, tip, "head")
        score = (mid - Vector(pole_w)).length
        if best is None or score < best[0]:
            best = (score, ang)
        pb.constraints.remove(c)
    for n in names:
        rig.pose.bones[n].matrix_basis = saved[n].copy()
    c = pb.constraints.new("IK")
    c.target, c.pole_target, c.chain_count = tgt, pole, chain
    c.pole_angle = math.radians(best[1])
    c.use_tail = True
    _bake(rig, names)
    err = (bone_world(rig, tip, "tail") - Vector(target_w)).length
    return err, hinge_angle(rig, tip)


WRIST = {"flex": 80.0, "ext": 60.0, "radial": 20.0, "ulnar": 30.0}  # ext kept below the 70 degree maximum


def wrist_angles(rig, hand):
    """(flexion, deviation) of hand relative to its forearm in degrees; flexion > 0 bends toward the palm."""
    pb = rig.pose.bones[hand]
    fa = rig.pose.bones[pb.parent.name].matrix.to_3x3()
    rel = (fa.inverted() @ pb.matrix.to_3x3()).to_euler("XYZ")
    return math.degrees(rel.x), math.degrees(rel.z)


def clamp_wrist(rig, hand, limits=WRIST):
    """Bring the wrist back inside its range by rotating the hand about its own axes (palm lifts off a surface
    rather than the wrist breaking). Returns the final angles."""
    flex, dev = wrist_angles(rig, hand)
    want_f = min(max(flex, -limits["ext"]), limits["flex"])
    want_d = min(max(dev, -limits["ulnar"]), limits["radial"])
    if abs(want_f - flex) > 0.1:
        local_rotate(rig, hand, "X", want_f - flex)
    if abs(want_d - dev) > 0.1:
        local_rotate(rig, hand, "Z", want_d - dev)
    return wrist_angles(rig, hand)


def place_hand(rig, hand, fingers_dir_w, palm_dir_w=(0, 0, -1)):
    """Orient a hand so its fingers point along fingers_dir_w and its palm faces palm_dir_w (world), keeping the wrist
    where IK put it, then clamp the wrist to its anatomical range. Returns the wrist (flexion, deviation)."""
    pb = rig.pose.bones[hand]
    y = Vector(fingers_dir_w).normalized()
    z = Vector(palm_dir_w)
    z = (z - z.dot(y) * y).normalized()
    x = y.cross(z).normalized()
    rot_w = Matrix((x, y, z)).transposed()
    rot_a = rig.matrix_world.inverted().to_3x3() @ rot_w
    m = rot_a.to_4x4()
    m.translation = pb.matrix.translation
    pb.matrix = m
    update()
    return clamp_wrist(rig, hand)


def settle_thumb(rig, side, span=(0.045, 0.07)):
    """Bring the thumb tip into the plane of the fingertips (palm side), a natural span away from the index base.
    The game_engine rest thumb points out of the palm, so on a flat hand it would prop the hand up off a surface.
    Grid search over the thumb base rotation about its local X and Z axes."""
    t1 = f"thumb_01_{side}"
    if t1 not in rig.pose.bones:
        return None
    pb = rig.pose.bones[t1]
    base = pb.matrix_basis.copy()
    hand = rig.pose.bones[f"hand_{side}"]
    n = (rig.matrix_world.to_3x3() @ hand.matrix.to_3x3()).col[2].normalized()  # palm normal
    k = bone_world(rig, f"middle_01_{side}")
    finger_plane = (bone_world(rig, f"index_03_{side}", "tail") - k).dot(n)
    idx = bone_world(rig, f"index_01_{side}")
    # only the thumb base changes, so the tip follows rigidly: tip(R) = M0 R M0^-1 tip0 (no scene updates needed)
    mw = rig.matrix_world
    m0 = pb.matrix.copy()
    tip0 = rig.pose.bones[f"thumb_03_{side}"].tail.copy()
    local_tip = m0.inverted() @ tip0
    best = None
    for ax in range(-60, 61, 4):
        for az in range(-60, 61, 4):
            r = Matrix.Rotation(math.radians(ax), 4, "X") @ Matrix.Rotation(math.radians(az), 4, "Z")
            tip = mw @ (m0 @ r @ local_tip)
            off = (tip - k).dot(n) - finger_plane
            d = (tip - idx).length
            cost = abs(off) * 4 + max(0.0, span[0] - d) + max(0.0, d - span[1]) + 0.0005 * (abs(ax) + abs(az)) / 6
            if best is None or cost < best[0]:
                best = (cost, ax, az, off, d)
    pb.matrix_basis = base @ Matrix.Rotation(math.radians(best[1]), 4, "X") @ Matrix.Rotation(math.radians(best[2]), 4, "Z")
    update()
    return best


def rest_fingers_on_plane(rig, side, plane_z, clearance=0.008, lo=-10.0, hi=45.0):
    """Curl each finger (all three joints equally, about local X) until its tip sits `clearance` above the world
    plane z = plane_z: fingers spread on a table, each touching it. Bisection on the curl per finger."""
    out = {}
    for f in ("index", "middle", "ring", "pinky"):
        names = [f"{f}_0{j}_{side}" for j in (1, 2, 3)]
        if any(n not in rig.pose.bones for n in names):
            continue
        base = {n: rig.pose.bones[n].matrix_basis.copy() for n in names}

        def tip_height(deg):
            for n in names:
                rig.pose.bones[n].matrix_basis = base[n] @ Matrix.Rotation(math.radians(deg), 4, "X")
            update()
            return bone_world(rig, names[-1], "tail").z - plane_z - clearance

        # tip height is not monotonic in the curl (a strongly curled finger tucks under and rises again), so scan
        # from straight toward curled for the first crossing of the plane, then bisect inside that step
        step = 5.0
        a, ha = lo, tip_height(lo)
        crossing = None
        d = lo + step
        while d <= hi + 1e-6:
            hd = tip_height(d)
            if (hd > 0) != (ha > 0):
                crossing = (a, ha, d)
                break
            a, ha = d, hd
            d += step
        if crossing is None:  # cannot touch within range: keep the curl that comes nearest
            best = min((abs(tip_height(x)), x) for x in (lo, (lo + hi) / 2, hi))[1]
            tip_height(best)
            out[f] = None
            continue
        a, ha, b = crossing
        for _ in range(10):
            m = (a + b) / 2
            hm = tip_height(m)
            if (hm > 0) == (ha > 0):
                a, ha = m, hm
            else:
                b = m
        tip_height((a + b) / 2)
        out[f] = round((a + b) / 2, 1)
    return out


def relax_fingers(rig, side, curl=(12.0, 18.0, 10.0), spread=4.0, thumb_curl=10.0):
    """A resting hand: each finger joint flexed a little (local +X), fingers fanned slightly, thumb relaxed."""
    fingers = ("index", "middle", "ring", "pinky")
    for i, f in enumerate(fingers):
        for j, deg in enumerate(curl, start=1):
            n = f"{f}_0{j}_{side}"
            if n in rig.pose.bones:
                local_rotate(rig, n, "X", deg)
        n = f"{f}_01_{side}"
        if n in rig.pose.bones:
            local_rotate(rig, n, "Z", (i - 1.5) * spread * (1 if side == "l" else -1))
    for j in (2, 3):
        n = f"thumb_0{j}_{side}"
        if n in rig.pose.bones:
            local_rotate(rig, n, "X", thumb_curl)


def fit_limb(rig, tip, elbow_w, wrist_w, step=15.0):
    """Two-bone IK that lands the middle joint (elbow, knee) on elbow_w and the end on wrist_w: sweep the pole around
    the limb axis and keep the solution whose middle joint ends nearest elbow_w. Returns (elbow_err, wrist_err)."""
    pb = rig.pose.bones[tip]
    names = [pb.parent.name, pb.name]
    S = bone_world(rig, pb.parent.name)
    E, W = Vector(elbow_w), Vector(wrist_w)
    pole = E + (E - (S + W) / 2).normalized() * 0.5
    tgt, pol = _empty(f"ik_target_{tip}", W), _empty(f"ik_pole_{tip}", pole)
    saved = {n: rig.pose.bones[n].matrix_basis.copy() for n in names}
    best = None
    ang = -180.0
    while ang < 180.0:
        for n in names:
            rig.pose.bones[n].matrix_basis = saved[n].copy()
        c = pb.constraints.new("IK")
        c.target, c.pole_target, c.chain_count, c.use_tail = tgt, pol, 2, True
        c.pole_angle = math.radians(ang)
        update()
        d = (bone_world(rig, tip) - E).length + (bone_world(rig, tip, "tail") - W).length
        if best is None or d < best[0]:
            best = (d, ang)
        pb.constraints.remove(c)
        ang += step
    for n in names:
        rig.pose.bones[n].matrix_basis = saved[n].copy()
    c = pb.constraints.new("IK")
    c.target, c.pole_target, c.chain_count, c.use_tail = tgt, pol, 2, True
    c.pole_angle = math.radians(best[1])
    _bake(rig, names)
    return (bone_world(rig, tip) - E).length, (bone_world(rig, tip, "tail") - W).length


def _sphere(theta, phi):
    import numpy as np
    return np.array([math.cos(phi) * math.cos(theta), math.cos(phi) * math.sin(theta), math.sin(phi)])


def nelder_mead(f, x0, step, iters=600, tol=1e-7):
    import numpy as np
    n = len(x0)
    pts = [np.array(x0, float)] + [np.array(x0, float) + np.eye(n)[i] * step[i] for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol:
            break
        c = sum(pts[:-1]) / n
        xr = c + (c - pts[-1]); fr = f(xr)
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1]); fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c); fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0] + 0.5 * (p - pts[0]) for p in pts]
                vals = [f(p) for p in pts]
    i = int(np.argmin(vals))
    return pts[i], vals[i]


def fold_arms(rig, body, regions, front="r", height=0.20, reach=0.08, seed=3, log=print, level=0.0, sym=0.0, hang=0.0, hug=30.0, hug_gap=0.06, elbow_fwd=0.07,
              elbow_at=None, anchor=0.0, overlap=0.0, wrist_at=None, anchor_axes=(1.0, 1.0, 1.0)):
    """Cross the arms over the chest by optimisation instead of typed directions.

    Each arm is four angles (elbow on a sphere of upper-arm length around the shoulder, wrist on a sphere of forearm
    length around the elbow). The cost asks for: each wrist `reach` m past the midline (crossed), both forearms outside
    the torso (signed distance to the posed torso surface, forearm radius measured from the mesh) and close to it,
    the `front` forearm in front of the other where they cross, the forearms about `height` m below the shoulders,
    and elbow flexion inside 0..150 degrees. The best of several starts is applied with fit_limb.
    regions: per-vertex region names from pose_check.vertex_regions(body)."""
    import numpy as np
    import random
    from mathutils.kdtree import KDTree
    import pose_check as pc
    P = rig.pose.bones
    bm = pc.posed_bmesh(body)
    bm.normal_update()
    co = np.array([v.co[:] for v in bm.verts]); nrm = np.array([v.normal[:] for v in bm.verts])
    bm.free()
    reg = np.array([r or "" for r in regions])
    torso = np.where(reg == "torso")[0]
    kd = KDTree(len(torso))
    for k, i in enumerate(torso):
        kd.insert(co[i], k)
    kd.balance()
    tco, tn = co[torso], nrm[torso]

    def radius(region, bone):
        a, b = np.array(bone_world(rig, bone)), np.array(bone_world(rig, bone, "tail"))
        pts = co[reg == region]
        t = np.clip((pts - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        # 90th percentile: limbs taper, and the thick end is what collides
        return float(np.percentile(np.linalg.norm(pts - (a + t[:, None] * (b - a)), axis=1), 90))

    S = {s: np.array(bone_world(rig, f"upperarm_{s}")) for s in "lr"}
    ua = {s: P[f"upperarm_{s}"].length for s in "lr"}
    fa = {s: P[f"lowerarm_{s}"].length for s in "lr"}
    rf = {s: radius(f"forearm_{s}", f"lowerarm_{s}") for s in "lr"}
    zc = float((S["l"][2] + S["r"][2]) / 2 - height)
    back = "l" if front == "r" else "r"
    def seg_dist(p, a, b):
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        return float(np.linalg.norm(p - (a + t * (b - a))))

    ru = {o: radius(f"upperarm_{o}", f"upperarm_{o}") for o in "lr"}
    log("fold_arms: forearm radius l %.3f r %.3f, upper %.3f, fore %.3f, target z %.3f" % (rf["l"], rf["r"], ua["l"], fa["l"], zc))

    def sd(p):
        q, k, _ = kd.find(p)
        return float(np.dot(p - tco[k], tn[k]))

    def chain(x):
        out = {}
        for j, s in enumerate("lr"):
            t1, p1, t2, p2 = x[4 * j:4 * j + 4]
            E = S[s] + ua[s] * _sphere(t1, p1)
            W = E + fa[s] * _sphere(t2, p2)
            out[s] = (E, W)
        return out

    # anchor weight per world axis (x across, y depth, z up): depth read off a single photo is unreliable, so the
    # concept can fix the arms in the picture plane and leave depth to the clearance terms
    AX = np.array(anchor_axes, float)

    def cost(x):
        ch = chain(x)
        c = 0.0
        sgn = {"l": 1.0, "r": -1.0}  # character's left is +X
        for s in "lr":
            E, W = ch[s]
            # crossed: the wrist reaches past the midline toward the other side
            c += 400 * max(0.0, reach + sgn[s] * W[0]) ** 2
            # elbow flexion within 0..150 degrees, and a natural fold of at least 60
            u, f = E - S[s], W - E
            flex = math.degrees(math.acos(max(-1, min(1, u @ f / (np.linalg.norm(u) * np.linalg.norm(f))))))
            c += 0.01 * max(0.0, flex - 150) ** 2 + 0.005 * max(0.0, 60 - flex) ** 2
            # elbow below and in front of the shoulder (no arms raised or pulled behind the back)
            c += 50 * max(0.0, E[2] - (S[s][2] - 0.15)) ** 2 + 50 * max(0.0, E[1] - S[s][1]) ** 2
            # forearm and hand-root samples outside the torso, but close to it
            for t in np.linspace(0.0, 1.15, 8):
                p = E + t * (W - E)
                # the back forearm rests against the stomach: no taper (a muscular forearm is thick most of its
                # length) and a wider margin; 3 mm with a tapered radius grazed the stomach on the fitted Commander
                taper = 0.25 if s == front else 0.0
                d = sd(p) - rf[s] * (1.0 - taper * min(t, 1.0))
                extra = (0.012 if s == front else 0.015)
                # "hug": how hard the forearm is held against the body (the concept's forearms press on the
                # lower chest; at the default 30 they floated forward once the elbows hung at the sides)
                c += 3000 * max(0.0, extra - d) ** 2 + hug * max(0.0, d - hug_gap) ** 2 * (t <= 1.0)
            # upper arm stays out of the chest
            for t in (0.5, 0.8, 1.0):
                p = S[s] + t * (E - S[s])
                c += 1000 * max(0.0, 0.03 - sd(p)) ** 2
            # the hand continues past the wrist: it needs room against the chest and clear of the other arm
            o = "r" if s == "l" else "l"
            Eo, Wo = ch[o]
            fd = (W - E) / np.linalg.norm(W - E)
            for t in (0.04, 0.08, 0.12):
                p = W + t * fd
                c += 3000 * max(0.0, 0.016 - sd(p)) ** 2
                for a, b, r in ((S[o], Eo, ru[o]), (Eo, Wo, rf[o])):
                    c += 3000 * max(0.0, r + 0.015 - seg_dist(p, a, b)) ** 2
            # forearm height
            c += 40 * ((E[2] + W[2]) / 2 - zc) ** 2
        # layering where they cross: front forearm nearer the camera (-Y) by its thickness
        Ef, Wf = ch[front]; Eb, Wb = ch[back]
        best = 1e9
        for a in np.linspace(0, 1, 9):
            pf = Ef + a * (Wf - Ef)
            for b in np.linspace(0, 1, 9):
                pb_ = Eb + b * (Wb - Eb)
                if abs(pf[0] - pb_[0]) < 0.02 and abs(pf[2] - pb_[2]) < 0.08:
                    gap = pb_[1] - pf[1]
                    best = min(best, gap)
                dist = np.linalg.norm(pf - pb_)
                c += 3000 * max(0.0, rf[front] + rf[back] - dist) ** 2 * (pf[1] > pb_[1])
        if best < 1e8:
            c += 2000 * max(0.0, rf[front] + rf[back] - best) ** 2
        # "overlap": both forearms at one height so they cross in an X, the front one over the back one, as in a
        # real crossed-arm stance; without it the layering rule was met by stacking one forearm above the other
        c += overlap * float((Ef[2] + Wf[2]) / 2 - (Eb[2] + Wb[2]) / 2) ** 2
        # "level": forearms stacked flat across the chest (the Commander's concept); "sym": both elbows at the same
        # height and the same distance out to the side, so the fold does not twist the shoulders
        for s in "lr":
            E, W = ch[s]
            c += level * (W[2] - E[2]) ** 2
        El, Er = ch["l"][0], ch["r"][0]
        c += sym * ((El[2] - Er[2]) ** 2 + (El[0] + Er[0]) ** 2)
        # "hang": upper arms hang from the shoulders with the elbows at the sides of the ribs, as a real crossed-arm
        # stance does; without it the solver swung the elbows forward and out, and the shoulder read as dislocated
        for s in "lr":
            E = ch[s][0]
            out = abs(E[0]) - abs(S[s][0])
            fwd = S[s][1] - E[1]
            c += hang * (max(0.0, out - 0.02) ** 2 + max(0.0, -out - 0.04) ** 2 + max(0.0, fwd - elbow_fwd) ** 2)
            # "elbow_at": [out, forward, down] of each elbow from its shoulder, read off the concept; the free
            # solve kept finding folds the checker passes but that do not look like the concept
            if elbow_at is not None:
                ea = elbow_at[s] if isinstance(elbow_at, dict) else elbow_at
                tgt = S[s] + np.array([sgn[s] * ea[0], -ea[1], -ea[2]])
                c += anchor * float((((E - tgt) ** 2) * AX).sum())
            if wrist_at is not None:  # the same for the wrist ("out" negative = across the body)
                W_ = ch[s][1]
                wa = wrist_at[s] if isinstance(wrist_at, dict) else wrist_at  # per side: the front arm sits higher
                tgt = S[s] + np.array([sgn[s] * wa[0], -wa[1], -wa[2]])
                c += anchor * float((((W_ - tgt) ** 2) * AX).sum())
        return c

    # start: elbows forward and slightly in, forearms across
    def start(rng):
        x = []
        for s, sg in (("l", 1), ("r", -1)):
            e = np.array([-sg * 0.15 + rng.uniform(-0.1, 0.1), -0.45 + rng.uniform(-0.2, 0.2), -0.88])
            w = np.array([-sg * 1.0, 0.1 + rng.uniform(-0.2, 0.2), 0.1 + rng.uniform(-0.15, 0.15)])
            for v in (e, w):
                v = v / np.linalg.norm(v)
                x += [math.atan2(v[1], v[0]), math.asin(v[2])]
        return np.array(x)

    rng = random.Random(seed)
    best = None
    for k in range(8):
        x, v = nelder_mead(cost, start(rng), [0.25] * 8, iters=900)
        x, v = nelder_mead(cost, x, [0.05] * 8, iters=600)
        log("fold_arms start %d cost %.5f" % (k, v))
        if best is None or v < best[1]:
            best = (x, v)
    ch = chain(best[0])
    for s in "lr":
        E, W = ch[s]
        err = fit_limb(rig, f"lowerarm_{s}", Vector(E), Vector(W))
        log("fold_arms %s: elbow %s wrist %s fit err %.3f %.3f" % (s, np.round(E, 3), np.round(W, 3), *err))
    # hands: search directions on a sphere for one that keeps the hand out of the torso and the other arm, close to
    # the forearm line (small wrist bend), then aim it with the palm toward the body
    gold = math.pi * (3 - math.sqrt(5))
    dirs = [np.array([math.cos(gold * i) * math.sqrt(1 - z * z), math.sin(gold * i) * math.sqrt(1 - z * z), z])
            for i, z in enumerate(np.linspace(-0.99, 0.99, 600))]
    for s in "lr":
        o = "r" if s == "l" else "l"
        W = np.array(bone_world(rig, f"lowerarm_{s}", "tail"))
        fdir = W - np.array(bone_world(rig, f"lowerarm_{s}"))
        fdir /= np.linalg.norm(fdir)
        segs = [(np.array(bone_world(rig, f"upperarm_{o}")), np.array(bone_world(rig, f"upperarm_{o}", "tail")),
                 ru[o]),
                (np.array(bone_world(rig, f"lowerarm_{o}")), np.array(bone_world(rig, f"lowerarm_{o}", "tail")),
                 rf[o])]
        best_d = None
        for d in dirs:
            bend = math.degrees(math.acos(max(-1, min(1, float(d @ fdir)))))
            if bend > 75:
                continue
            c = 0.0002 * bend ** 2
            for t in (0.03, 0.06, 0.09, 0.12):
                p = W + t * d
                c += 3000 * max(0.0, 0.018 - sd(p)) ** 2
                for a, b, r in segs:
                    c += 3000 * max(0.0, r + 0.016 - seg_dist(p, a, b)) ** 2
            if best_d is None or c < best_d[0]:
                best_d = (c, d)
        q, k, _ = kd.find(W)
        palm = -tn[k]
        place_hand(rig, f"hand_{s}", Vector(best_d[1]), palm_dir_w=Vector(palm))
        log("fold_arms hand %s: dir %s cost %.4f" % (s, np.round(best_d[1], 2), best_d[0]))
    return best[1]


def settle_grip(rig, body, side, touch, curls=(35, 28, 22, 16, 10, 5, 0), log=print):
    """Curl the fingers of `side` as far as they go without sinking into what the hand holds: try curl amounts from
    tight to open and keep the first whose pose_check shows no hand overlap above the `touch` ceilings."""
    import pose_check as pc
    for c in curls:
        relax_fingers(rig, side, curl=(c, c * 1.2, c * 0.8))
        rep = pc.check(body, touch=touch)
        bad = [r for r in rep["self"] if f"hand_{side}" in r["regions"]]
        if not bad:
            log("settle_grip %s: curl %d" % (side, c))
            return c
    log("settle_grip %s: no curl clears the hand" % side)
    return None
