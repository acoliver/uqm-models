"""Interpenetration and contact test for a posed, rigged character (Blender, headless).

    blender -b scene.blend -P pose_check.py -- out.json [--body Human] [--contacts contacts.json]

Each body face is labelled with the anatomical region of its dominant bone (vertex groups named after bones), the posed
body is evaluated with only its Armature modifier active, and a world-space BVH overlap finds intersecting faces.
Pairs inside one region or between neighbouring regions (armpit, groin, elbow crease) are ignored; anything else, such
as a forearm inside the torso, is reported. The other skinned meshes (clothes, jewellery) are tested against body
regions they do not belong to, props tagged with a "pose_prop" custom property (couch, console) are tested
against every body region not listed in their "pose_prop_allowed" property, and optional contacts ("elbow_l must be within 0.01 m of object Couch") are measured.

Writes a JSON report and exits with code 1 if any check fails, so it can gate a build.
"""
import json
import sys
from collections import Counter, defaultdict

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

REGIONS = {
    "head": ["head"], "neck": ["neck_01", "neck_02", "neck"],
    "torso": ["Root", "root", "pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05",
              "clavicle_l", "clavicle_r"],
}
for s in ("l", "r"):
    REGIONS[f"upperarm_{s}"] = [f"upperarm_{s}", f"upperarm_twist_01_{s}"]
    REGIONS[f"forearm_{s}"] = [f"lowerarm_{s}", f"lowerarm_twist_01_{s}"]
    REGIONS[f"hand_{s}"] = [f"hand_{s}"] + [f"{f}_0{i}_{s}" for f in ("index", "middle", "ring", "pinky", "thumb")
                                           for i in (1, 2, 3)]
    REGIONS[f"thigh_{s}"] = [f"thigh_{s}", f"thigh_twist_01_{s}"]
    REGIONS[f"calf_{s}"] = [f"calf_{s}", f"calf_twist_01_{s}"]
    REGIONS[f"foot_{s}"] = [f"foot_{s}", f"ball_{s}"]
BONE_REGION = {b: r for r, bones in REGIONS.items() for b in bones}

NEIGHBOURS = {("head", "neck"), ("neck", "torso"), ("thigh_l", "thigh_r")}
for s in ("l", "r"):
    NEIGHBOURS |= {("torso", f"upperarm_{s}"), (f"upperarm_{s}", f"forearm_{s}"), (f"forearm_{s}", f"hand_{s}"),
                   ("torso", f"thigh_{s}"), (f"thigh_{s}", f"calf_{s}"), (f"calf_{s}", f"foot_{s}")}
NEIGHBOURS |= {(b, a) for a, b in NEIGHBOURS}


def args():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = a[0] if a else "pose_check.json"
    body = a[a.index("--body") + 1] if "--body" in a else None
    contacts = a[a.index("--contacts") + 1] if "--contacts" in a else None
    return out, body, contacts


def find_body(name):
    if name:
        return bpy.data.objects[name]
    cands = [o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)]
    return max(cands, key=lambda o: len(o.data.vertices))


def vertex_regions(obj):
    """Region of each vertex's dominant bone. MPFB bodies carry hidden helper geometry (joint cubes, tights, skirt
    helpers) outside the 'body' vertex group used by their Mask modifier; those vertices get no region."""
    names = {g.index: g.name for g in obj.vertex_groups}
    body_group = obj.vertex_groups.get("body")
    covered = obj.vertex_groups.get("covered")  # skin hidden under clothes (build_human.hide_body_under) still counts
    real = {g.index for g in (body_group, covered) if g is not None}
    out = []
    for v in obj.data.vertices:
        if body_group is not None and not any(g.group in real and g.weight > 0 for g in v.groups):
            out.append(None)
            continue
        best, bw = None, 0.0
        for g in v.groups:
            r = BONE_REGION.get(names.get(g.group))
            if r and g.weight > bw:
                best, bw = r, g.weight
        out.append(best)
    return out


def posed_bmesh(obj):
    """World-space bmesh of obj deformed by its armature only (other modifiers off so vertex indices are kept)."""
    saved = []
    for m in obj.modifiers:
        saved.append((m, m.show_viewport))
        m.show_viewport = m.type == "ARMATURE"
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.transform(ev.matrix_world)
    ev.to_mesh_clear()
    for m, vis in saved:
        m.show_viewport = vis
    bpy.context.view_layer.update()
    bm.faces.ensure_lookup_table()
    return bm


def face_regions(bm, vreg):
    out = []
    for f in bm.faces:
        c = Counter(vreg[v.index] for v in f.verts if vreg[v.index])
        out.append(c.most_common(1)[0][0] if c else None)
    return out


def summarise(pairs, bma, bmb, rega, regb, skip):
    groups = defaultdict(list)
    for i, j in pairs:
        ra, rb = rega[i], (regb[j] if regb is not None else None)
        key = skip(ra, rb)
        if key is None:
            continue
        groups[key].append((bma.faces[i].calc_center_median() + bmb.faces[j].calc_center_median()) / 2)
    res = []
    for key, pts in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        c = sum(pts, Vector()) / len(pts)
        res.append({"regions": list(key), "face_pairs": len(pts), "centre": [round(x, 4) for x in c]})
    return res


def check(body, contacts=None, ignore_objects=(), touch=None):
    """Return the report dict for the current pose of body (see module doc). contacts: list of
    {"bone", "object", "at": "head"|"tail", "max"}; ignore_objects: names of meshes not to test; touch: intended
    body-on-body contacts {("forearm_r", "torso"): max_face_pairs} (crossed arms, a hand on an arm). A pair that
    touches crosses only a few faces; more than the ceiling means it sinks in and fails."""
    vreg = vertex_regions(body)
    bm = posed_bmesh(body)
    freg = face_regions(bm, vreg)
    tree = BVHTree.FromBMesh(bm)

    def self_skip(ra, rb):
        if ra is None or rb is None or ra == rb or (ra, rb) in NEIGHBOURS:
            return None
        return tuple(sorted((ra, rb)))

    report = {"body": body.name, "self": summarise(tree.overlap(tree), bm, bm, freg, freg, self_skip),
              "attachments": [], "props": [], "contacts": [], "touching": []}
    ceilings = {tuple(sorted(k)): v for k, v in (touch or {}).items()}
    for item in list(report["self"]):
        lim = ceilings.get(tuple(item["regions"]))
        if lim is not None and item["face_pairs"] <= lim:
            report["self"].remove(item)
            report["touching"].append(item)
    rig = next(m.object for m in body.modifiers if m.type == "ARMATURE")
    for o in bpy.data.objects:
        if o is body or o.type != "MESH" or o.name in ignore_objects:
            continue
        skinned = any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers)
        if skinned and any(k in o.name.lower() for k in ("eyebrow", "eyelash", "teeth", "tongue", "high-poly", "eye")):
            continue
        if skinned:
            # clothes and jewellery may touch the regions they are skinned to and their neighbours, nothing else
            own = {r for r in vertex_regions(o) if r}
            allowed = own | {b for a, b in NEIGHBOURS if a in own}
            obm = posed_bmesh(o)
        elif o.get("pose_prop"):
            # props (couch, console): the body may rest on them but not sink in; contact regions are allowed
            allowed = set(o.get("pose_prop_allowed", "").split(",")) - {""}
            obm = bmesh.new()
            dg = bpy.context.evaluated_depsgraph_get()
            ev = o.evaluated_get(dg)
            me = ev.to_mesh()
            obm.from_mesh(me)
            obm.transform(ev.matrix_world)
            ev.to_mesh_clear()
            obm.faces.ensure_lookup_table()
        else:
            continue
        otree = BVHTree.FromBMesh(obm)

        def skip(ra, rb, allowed=allowed, name=o.name):
            if ra is None or ra in allowed:
                return None
            return (ra, name)

        report["attachments" if skinned else "props"] += summarise(tree.overlap(otree), bm, obm, freg, None, skip)
        if not skinned and allowed:
            # regions allowed to rest on a prop may touch it but not sink into it
            limit = float(o.get("pose_prop_sink", 0.01))
            depth = {}
            for v in bm.verts:
                r = vreg[v.index]
                if r not in allowed:
                    continue
                loc, nrm, _, dist = otree.find_nearest(v.co)
                # inside: the point lies behind the nearest face, along its inward normal (an edge-on match is outside)
                if loc is not None and dist > 1e-6 and (v.co - loc).normalized().dot(nrm) < -0.7 \
                        and dist > depth.get(r, (0.0,))[0]:
                    depth[r] = (dist, v.co.copy(), nrm.copy())
            for r, (d, at, nrm) in depth.items():
                if d > limit:
                    report["props"].append({"regions": [r, o.name + " (sinks)"], "face_pairs": 0,
                                            "depth": round(d, 4), "centre": [round(x, 4) for x in at],
                                            "normal": [round(x, 3) for x in nrm]})
        obm.free()

    dg = bpy.context.evaluated_depsgraph_get()
    for c in contacts or []:
        pb = rig.pose.bones[c["bone"]]
        p = rig.matrix_world @ (pb.head if c.get("at", "head") == "head" else pb.tail)
        tgt = bpy.data.objects[c["object"]]
        ev = tgt.evaluated_get(dg)
        ok, loc, _, _ = ev.closest_point_on_mesh(ev.matrix_world.inverted() @ p)
        d = (ev.matrix_world @ loc - p).length if ok else 1e9
        report["contacts"].append({"bone": c["bone"], "object": c["object"], "distance": round(d, 4),
                                   "max": c.get("max", 0.02), "ok": d <= c.get("max", 0.02)})
    bm.free()
    report["ok"] = (not report["self"] and not report["attachments"] and not report["props"]
                    and all(c["ok"] for c in report["contacts"]))
    return report


def short(report):
    return json.dumps({k: [(r["regions"], r["face_pairs"]) for r in report.get(k, [])]
                       for k in ("self", "attachments", "props", "touching")}
                      | {"contacts": [(c["bone"], c["object"], c["distance"]) for c in report["contacts"]]})


def main():
    out, body_name, contacts_path = args()
    body = find_body(body_name)
    report = check(body, json.load(open(contacts_path)) if contacts_path else None)
    json.dump(report, open(out, "w"), indent=1)
    print("POSE_CHECK", "PASS" if report["ok"] else "FAIL", short(report))
    sys.stdout.flush()
    if not report["ok"]:
        import os
        os._exit(1)


if __name__ == "__main__":
    main()
