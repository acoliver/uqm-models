"""Small bpy helpers shared by the Blender stages (runs inside Blender)."""
import hashlib

import numpy as np


def mesh_arrays(me):
    n = len(me.vertices)
    co = np.zeros(n * 3)
    me.vertices.foreach_get("co", co)
    me.calc_loop_triangles()
    tris = np.zeros(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", tris)
    return co.reshape(-1, 3), tris.reshape(-1, 3)


def evaluated_co(obj, depsgraph):
    ev = obj.evaluated_get(depsgraph)
    me = ev.to_mesh()
    co = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    return co.reshape(-1, 3)


def group_weights(obj, names):
    idx = {obj.vertex_groups[n].index for n in names if n in obj.vertex_groups}
    w = np.zeros(len(obj.data.vertices))
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group in idx:
                w[v.index] = max(w[v.index], g.weight)
    return w


def action_fingerprint(rig):
    """Name, curve count and a hash of every keyframe of the rig's active action."""
    h = hashlib.sha256()
    act = rig.animation_data.action if rig.animation_data else None
    if act is None:
        return "no-action"
    h.update(act.name.encode())
    curves = sorted(act.fcurves, key=lambda c: (c.data_path, c.array_index))
    for fc in curves:
        h.update(f"{fc.data_path}[{fc.array_index}]".encode())
        pts = np.zeros(len(fc.keyframe_points) * 2)
        fc.keyframe_points.foreach_get("co", pts)
        h.update(pts.tobytes())
    return f"{act.name}:{len(curves)}:{h.hexdigest()}"
