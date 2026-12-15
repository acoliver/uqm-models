"""Reshape an MPFB body to measured proportions (imported by build_human.py; Blender).

A fit file (made by fit_body.py from reference images) holds scale factors per body part:
  torso_sx, torso_sy   width and depth factors at torso levels (hip line 0 .. shoulder line 1, then 1.08)
  uarm, farm           upper arm and forearm thickness factors at 5 points along the limb
  thigh, calf          leg width factors (x) at 5 points; thigh_d, calf_d depth factors (y)
  neck_w, neck_d       neck width and depth factors
  head                 uniform head scale about the top of the neck
Each part has its own displacement (scale about the torso centre line, about a limb's bone axis, or about the neck
for the head), and every vertex takes the blend of the displacements of the parts its skin weights belong to, so
joints stay smooth. The result is a shape key "fit" at value 1; MPFB places the rig, clothes, eyes and teeth from
the shape-key mix, so everything added afterwards follows the new body. The fit is applied with a temporary rig
(for the weights and joint positions), which is removed so the real rig is placed on the new shape.
"""
import numpy as np

TS = [0.2, 0.35, 0.5, 0.65, 0.8]
LEVELS = [i / 10 for i in range(11)] + [1.08]
REGION = {"pelvis": "torso", "spine_01": "torso", "spine_02": "torso", "spine_03": "torso", "clavicle_l": "torso",
          "clavicle_r": "torso", "neck_01": "neck", "head": "head"}
for s in "lr":
    REGION.update({f"upperarm_{s}": f"uarm_{s}", f"lowerarm_{s}": f"farm_{s}", f"thigh_{s}": f"thigh_{s}",
                   f"calf_{s}": f"calf_{s}", f"hand_{s}": f"hand_{s}"})
    for f_ in ("index", "middle", "ring", "pinky", "thumb"):
        for i in (1, 2, 3):
            REGION[f"{f_}_0{i}_{s}"] = f"hand_{s}"


def mix_co(basemesh):
    k = basemesh.shape_key_add(name="_fitmix", from_mix=True)
    co = np.array([d.co[:] for d in k.data])
    basemesh.shape_key_remove(k)
    return co


def interp(xs, vals, x):
    vals = np.asarray(vals, float)
    return np.interp(x, xs, vals)


def displacement(basemesh, rig, fit, log=print):
    co = mix_co(basemesh)
    n = len(co)
    names = {g.index: g.name for g in basemesh.vertex_groups}
    W = {}
    for v in basemesh.data.vertices:
        for g in v.groups:
            r = REGION.get(names.get(g.group))
            if r and g.weight > 0:
                W.setdefault(r, np.zeros(n))[v.index] += g.weight
    tot = sum(W.values())
    has = tot > 1e-6
    log("fit: %d of %d vertices weighted to fitted parts" % (int(has.sum()), n))
    M = rig.matrix_world
    B = {b.name: (np.array((M @ b.head_local)[:]), np.array((M @ b.tail_local)[:])) for b in rig.data.bones}
    z_hip = np.mean([B["thigh_l"][0][2], B["thigh_r"][0][2]])
    z_sh = np.mean([B["upperarm_l"][0][2], B["upperarm_r"][0][2]])
    disp = {}
    # torso: width about the centre plane x = 0, depth about the band's own centre
    lv = (co[:, 2] - z_hip) / (z_sh - z_hip)
    sx = interp(LEVELS, fit["torso_sx"], np.clip(lv, 0, 1.08))
    sy = interp(LEVELS, fit["torso_sy"], np.clip(lv, 0, 1.08))
    tor = W.get("torso", np.zeros(n)) > 0.3
    bands = np.linspace(-0.2, 1.3, 31)
    yc_b = []
    for b0 in bands:
        sel = tor & (np.abs(lv - b0) < 0.05)
        yc_b.append((co[sel, 1].min() + co[sel, 1].max()) / 2 if sel.sum() > 10 else np.nan)
    yc_b = np.array(yc_b)
    ok = ~np.isnan(yc_b)
    yc = np.interp(lv, bands[ok], yc_b[ok])
    d = np.zeros_like(co)
    d[:, 0] = (sx - 1) * co[:, 0]
    d[:, 1] = (sy - 1) * (co[:, 1] - yc)
    disp["torso"] = d
    # the arms ride on the torso: each arm moves with the torso's displacement at its shoulder joint
    shoulder_t = {}
    for s in "lr":
        p = B[f"upperarm_{s}"][0]
        lv_p = (p[2] - z_hip) / (z_sh - z_hip)
        yc_p = np.interp(lv_p, bands[ok], yc_b[ok])
        shoulder_t[s] = np.array([(interp(LEVELS, fit["torso_sx"], min(max(lv_p, 0), 1.08)) - 1) * p[0],
                                  (interp(LEVELS, fit["torso_sy"], min(max(lv_p, 0), 1.08)) - 1) * (p[1] - yc_p), 0])
    # limbs: about the bone axis
    for s in "lr":
        for part, bone, key, keyd in (("uarm", f"upperarm_{s}", "uarm", None), ("farm", f"lowerarm_{s}", "farm", None),
                                      ("thigh", f"thigh_{s}", "thigh", "thigh_d"),
                                      ("calf", f"calf_{s}", "calf", "calf_d")):
            a, b = B[bone]
            ax = b - a
            L = np.linalg.norm(ax)
            u = ax / L
            t = np.clip(((co - a) @ u) / L, 0, 1)
            q = a + np.outer(t * L, u)
            r = co - q
            r_perp = r - np.outer(r @ u, u)
            f = interp(TS, fit[key], t)
            if keyd:  # legs: width along x from the front view, depth along y from the side view
                fd = interp(TS, fit[keyd], t)
                d = np.zeros_like(co)
                d[:, 0] = (f - 1) * r_perp[:, 0]
                d[:, 1] = (fd - 1) * r_perp[:, 1]
            else:
                d = (f - 1)[:, None] * r_perp + shoulder_t[s]
            disp[f"{part}_{s}"] = d
        disp[f"hand_{s}"] = np.tile(shoulder_t[s], (n, 1))
    # neck: width and depth about its axis, and its length (stretched up from its base; the head rides on top)
    a, b = B["neck_01"]
    c = (a + b) / 2
    kl = fit.get("neck_len", 1.0)
    lift = (kl - 1) * (b[2] - a[2])
    d = np.zeros_like(co)
    d[:, 0] = (fit.get("neck_w", 1.0) - 1) * (co[:, 0] - c[0])
    d[:, 1] = (fit.get("neck_d", 1.0) - 1) * (co[:, 1] - c[1])
    d[:, 2] = (kl - 1) * np.clip(co[:, 2] - a[2], 0, None)
    disp["neck"] = d
    # head: uniform about the top of the neck, lifted with the neck
    pivot = B["head"][0]
    disp["head"] = (fit.get("head", 1.0) - 1) * (co - pivot) + np.array([0, 0, lift])
    out = np.zeros_like(co)
    for r, w in W.items():
        if r in disp:
            out += w[:, None] * disp[r]
    out[has] /= tot[has][:, None]
    # unweighted helper geometry (joint cubes, clothes helpers) follows its nearest weighted vertex
    if (~has).any():
        from mathutils.kdtree import KDTree
        kd = KDTree(int(has.sum()))
        idx = np.where(has)[0]
        for k, i in enumerate(idx):
            kd.insert(co[i], k)
        kd.balance()
        for i in np.where(~has)[0]:
            _, k, _ = kd.find(co[i])
            out[i] = out[idx[k]]
    if fit.get("face_disp"):
        # per-vertex face shape from fit_ict.py's transfer (computed on this body fit without a face)
        import os
        fd = fit["face_disp"]
        if not os.path.isabs(fd):
            fd = os.path.join(fit.get("_dir", ""), fd)
        out += np.load(fd)["disp"]
        log("fit: face shape from", fd)
    if fit.get("head_sx"):
        # lateral width of the lower face and neck per height: rows between the eye line (0) and the chin (1),
        # continuing into the neck, from fit_head.py
        hs = fit["head_sx"]
        f = (hs["eye_z"] - (co[:, 2] + out[:, 2])) / (hs["eye_z"] - hs["chin_z"])
        sxv = np.interp(f, hs["f"], hs["sx"], left=1.0, right=hs["sx"][-1])
        w = np.clip(W.get("head", np.zeros(n)) + W.get("neck", np.zeros(n)), 0, 1)
        out[:, 0] += (sxv - 1) * (co[:, 0] + out[:, 0]) * w
        log("fit: head width rows", [round(x, 3) for x in hs["sx"]])
    face = fit.get("face")
    if face:
        out += face_rbf(co + out, np.array(face), W.get("head", np.zeros(n)) + 0.5 * W.get("neck", np.zeros(n)), log)
    log("fit: max displacement %.1f mm" % (np.abs(out).max() * 1000))
    return co, out


def face_rbf(co, face, wgt, log=print, sigma=0.025, reg=0.08, merge=0.005):
    """Spread control displacements (rows [vertex, dx, dy, dz]) over the head with Gaussian radial basis functions.
    The motion fades to nothing about two sigmas away, so the back of the skull and the neck stay put while the
    jaw, cheeks and brow move together. Controls closer than `merge` are averaged and the system is regularised
    (`reg`, a smoothing fit, not exact interpolation): neighbouring controls that disagree by a few millimetres
    otherwise make the exact solution oscillate into spikes centimetres high."""
    idx = face[:, 0].astype(int)
    P0 = co[idx]
    D0 = face[:, 1:4]
    cell = np.floor(P0 / merge).astype(np.int64)
    _, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.ravel()
    m = inv.max() + 1
    P = np.zeros((m, 3))
    D = np.zeros((m, 3))
    cnt = np.zeros(m)
    np.add.at(P, inv, P0)
    np.add.at(D, inv, D0)
    np.add.at(cnt, inv, 1)
    P /= cnt[:, None]
    D /= cnt[:, None]
    r2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    K = np.exp(-r2 / sigma ** 2) + reg * np.eye(len(P))
    Wt = np.linalg.solve(K, D)
    sel = np.where(wgt > 0.05)[0]
    out = np.zeros_like(co)
    for c0 in range(0, len(sel), 4000):
        ch = sel[c0:c0 + 4000]
        k = np.exp(-((co[ch, None, :] - P[None, :, :]) ** 2).sum(-1) / sigma ** 2)
        out[ch] = (k @ Wt) * np.clip(wgt[ch], 0, 1)[:, None]
    log("fit: face %d controls, max %.1f mm" % (len(P), np.abs(out).max() * 1000))
    return out


def apply_fit(basemesh, rig, fit, log=print):
    """Add the "fit" shape key to basemesh. The caller removes `rig` and adds the real rig afterwards."""
    import bpy
    co, d = displacement(basemesh, rig, fit, log)
    kb = basemesh.data.shape_keys.key_blocks
    basis = np.array([v.co[:] for v in kb["Basis"].data])
    key = basemesh.shape_key_add(name="fit", from_mix=False)
    key.data.foreach_set("co", (basis + d).ravel())
    key.value = 1.0
    return key


def remove_rig(basemesh, rig):
    import bpy
    bones = {b.name for b in rig.data.bones}
    for m in [m for m in basemesh.modifiers if m.type == "ARMATURE"]:
        basemesh.modifiers.remove(m)
    for g in [g for g in basemesh.vertex_groups if g.name in bones]:
        basemesh.vertex_groups.remove(g)
    basemesh.parent = None
    data = rig.data
    bpy.data.objects.remove(rig, do_unlink=True)
    bpy.data.armatures.remove(data)
