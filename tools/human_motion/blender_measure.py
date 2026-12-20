"""bpy helpers shared by the human_motion Blender stages (runs inside Blender)."""
from __future__ import annotations

import hashlib
import json
import math

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from human_motion import rotations as rot
from human_motion.config import ArcVariant, from_dict
from human_motion.plan import MotionPlan
from human_motion.regions import pair_key, pair_kind, polygon_regions, region_of


def load_cfg(path):
    with open(path) as fh:
        return from_dict(json.load(fh))


def action_fingerprint(act) -> str:
    """Same digest as human_transfer.blender_common.action_fingerprint, for any action datablock."""
    if act is None:
        return "no-action"
    h = hashlib.sha256()
    h.update(act.name.encode())
    curves = sorted(act.fcurves, key=lambda c: (c.data_path, c.array_index))
    for fc in curves:
        h.update(f"{fc.data_path}[{fc.array_index}]".encode())
        pts = np.zeros(len(fc.keyframe_points) * 2)
        fc.keyframe_points.foreach_get("co", pts)
        h.update(pts.tobytes())
    return f"{act.name}:{len(curves)}:{h.hexdigest()}"


def evaluated(obj) -> np.ndarray:
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    co = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    co = co.reshape(-1, 3)
    mw = np.array(obj.matrix_world)
    return co @ mw[:3, :3].T + mw[:3, 3]


def bone_matrices(rig, names) -> np.ndarray:
    return np.array([np.array(rig.pose.bones[n].matrix) for n in names])


def pose_eulers(rig) -> dict:
    return {pb.name: tuple(float(x) for x in pb.rotation_euler) for pb in rig.pose.bones}


def rest_rotations(rig) -> dict:
    return {b.name: np.array(b.matrix_local.to_3x3()) for b in rig.data.bones}


def plan_from(capture, cfg, arc_dict) -> MotionPlan:
    names = [str(n) for n in capture["bone_names"]]
    neutral = {n: tuple(capture["neutral_euler"][i]) for i, n in enumerate(names)}
    fold = {n: tuple(capture["fold_euler"][i]) for i, n in enumerate(names)}
    rest = {n: capture["rest_rot"][i] for i, n in enumerate(names)}
    return MotionPlan(neutral, fold, rest, cfg, ArcVariant(**arc_dict))


def mesh_topology(me):
    polys = [tuple(p.vertices) for p in me.polygons]
    me.calc_loop_triangles()
    tris = np.zeros(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", tris)
    return polys, tris.reshape(-1, 3)


class Crossings:
    """Exact non-adjacent region crossings with the rules of scratch/human-lab/fold-fit/evaluate.py: vertex region
    = largest deform weight, polygon region = majority, BVH polygon overlaps excluding polygons sharing a vertex."""

    def __init__(self, body, rig):
        bones = set(rig.data.bones.keys())
        group_region = {g.index: region_of(g.name) for g in body.vertex_groups if g.name in bones}
        vreg = []
        for v in body.data.vertices:
            best = max(((g.weight, group_region[g.group]) for g in v.groups if g.group in group_region),
                       default=(0.0, "torso"))
            vreg.append(best[1])
        self.vregion = np.asarray(vreg, dtype=object)
        self.polys, _ = mesh_topology(body.data)
        self.pregion = polygon_regions(self.vregion, self.polys)
        self.regions = [r for r in sorted(set(self.pregion)) if r != "leg"]
        self.region_polys = {r: np.flatnonzero(self.pregion == r) for r in self.regions}
        self.pverts = [frozenset(p) for p in self.polys]

    def count(self, co) -> tuple:
        verts = [Vector(c) for c in co]
        trees = {r: BVHTree.FromPolygons(verts, [self.polys[i] for i in ids]) for r, ids in self.region_polys.items()}
        nonadj, adj = {}, {}
        for i, a in enumerate(self.regions):
            for b in self.regions[i + 1:]:
                kind = pair_kind(a, b)
                if kind == "skip":
                    continue
                ia, ib = self.region_polys[a], self.region_polys[b]
                n = sum(1 for pa, pb in trees[a].overlap(trees[b]) if not (self.pverts[ia[pa]] & self.pverts[ib[pb]]))
                if n:
                    (adj if kind == "adjacent" else nonadj)[pair_key(a, b)] = n
        return nonadj, adj


def hand_clearance(co, crossings: Crossings) -> dict:
    """Smallest distance (m) from each hand's vertices to the torso-region surface."""
    verts = [Vector(c) for c in co]
    tree = BVHTree.FromPolygons(verts, [crossings.polys[i] for i in crossings.region_polys["torso"]])
    out = {}
    for s in ("l", "r"):
        idx = np.flatnonzero(crossings.vregion == "hand_" + s)
        out[s] = float(min(tree.find_nearest(verts[i])[3] for i in idx)) if len(idx) else float("nan")
    return out


def triangle_overlaps(co, tris_a, tris_b) -> int:
    if not len(tris_a) or not len(tris_b):
        return 0
    verts = [Vector(c) for c in co]
    ta = BVHTree.FromPolygons(verts, tris_a.tolist(), all_triangles=True)
    tb = BVHTree.FromPolygons(verts, tris_b.tolist(), all_triangles=True)
    return sum(1 for i, j in ta.overlap(tb) if not set(tris_a[i]) & set(tris_b[j]))


def angle_deg(a, b) -> float:
    return math.degrees(rot.quat_angle(a, b))
