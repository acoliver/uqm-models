"""Blender runner for matched Commander arm-correction motion comparisons.

Run with Blender 4.5 in background mode and pass -- input.blend output_dir.
The source blend is loaded read-only; all render and metric artifacts go to output_dir.
"""

import csv
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree


BODY_NAME = "Commander.NativeBody.NOT_DELIVERABLE"
RIG_NAME = "Commander.NativeRig"
VARIANTS = {
    "A_neutral_no_fold": (),
    "B_legacy_fold": ("CommanderV7.positive.R", "CommanderV7.negative.R",
                       "CommanderV8.Alpha075.positive.R", "CommanderV8.Alpha075.negative.R"),
    "C_saved_V18_only_incomplete_t06": ("CommanderV7.positive.R", "CommanderV7.negative.R",
                                         "CommanderV8.Alpha075.positive.R", "CommanderV8.Alpha075.negative.R",
                                         "V18_FIELD_TRIAL"),
}
MOTIONS = (
    {"name": "neutral", "shoulder": 0, "elbow": 0, "pronation": 0, "driver_twist": 0, "driver_swing": 0},
    {"name": "open_bend_30", "shoulder": 20, "elbow": 30, "pronation": 0, "driver_twist": 0, "driver_swing": 0},
    {"name": "open_bend_65", "shoulder": 20, "elbow": 65, "pronation": 0, "driver_twist": 0, "driver_swing": 0},
    {"name": "open_bend_95", "shoulder": 20, "elbow": 95, "pronation": 0, "driver_twist": 0, "driver_swing": 0},
    {"name": "pronate_plus45", "shoulder": 0, "elbow": 25, "pronation": 45, "driver_twist": 0, "driver_swing": 0},
    {"name": "pronate_minus45", "shoulder": 0, "elbow": 25, "pronation": -45, "driver_twist": 0, "driver_swing": 0},
    {"name": "fold_target", "shoulder": 75, "elbow": 125, "pronation": 20, "driver_twist": 15, "driver_swing": 8},
    {"name": "fold_mid_release", "shoulder": 38, "elbow": 78, "pronation": 10, "driver_twist": 12, "driver_swing": 8},
    {"name": "release", "shoulder": 10, "elbow": 20, "pronation": 0, "driver_twist": 0, "driver_swing": 0},
)


def _coords(mesh):
    return np.asarray([tuple(v.co) for v in mesh.vertices], dtype=np.float64)


AXES = {"shoulder": (1, 0, 0), "elbow": (1, 0, 0), "pronation": (0, 1, 0)}
_local_crease_angles = None


def _set_pose(rig, motion):
    shoulder = rig.pose.bones["shoulder.R"]
    # The saved corrective drivers read shoulder.R ROT_X/Y/Z independently of the FK swing.
    shoulder.rotation_mode = "XYZ"
    shoulder.rotation_euler = (math.radians(motion.get("driver_twist", 0)),
                               math.radians(motion.get("driver_swing", 0)), 0.0)
    for name in ("upper_arm_fk.R", "forearm_fk.R", "hand_fk.R"):
        rig.pose.bones[name].rotation_mode = "QUATERNION"
        rig.pose.bones[name].rotation_quaternion = Quaternion((1, 0, 0), 0)
    rig.pose.bones["upper_arm_fk.R"].rotation_quaternion = Quaternion(AXES["shoulder"], math.radians(motion["shoulder"]))
    bend = Quaternion(AXES["elbow"], math.radians(motion["elbow"]))
    twist = Quaternion(AXES["pronation"], math.radians(motion["pronation"]))
    rig.pose.bones["forearm_fk.R"].rotation_quaternion = bend @ twist
    bpy.context.view_layer.update()


def _bone_vectors(rig):
    bpy.context.view_layer.update()
    evaluated = rig.evaluated_get(bpy.context.evaluated_depsgraph_get())
    result = {}
    for name in ("upper_arm_fk.R", "forearm_fk.R", "hand_fk.R"):
        bone = evaluated.pose.bones[name]
        result[name] = np.asarray(rig.matrix_world.to_3x3() @ (bone.tail-bone.head), dtype=float)
    result["wrist"] = np.asarray(rig.matrix_world @ evaluated.pose.bones["hand_fk.R"].head, dtype=float)
    return result


def _calibrate_axes(rig):
    from mathutils import Vector
    observations = {}
    origin = _bone_vectors(rig)
    axes = {"X": (1,0,0), "Y": (0,1,0), "Z": (0,0,1)}
    for control in ("upper_arm_fk.R", "forearm_fk.R"):
        bone = rig.pose.bones[control]
        bone.rotation_mode = "QUATERNION"
        observations[control] = {}
        for label, axis in axes.items():
            values = []
            for sign in (-1, 1):
                bone.rotation_quaternion = Quaternion(axis, math.radians(5*sign))
                current = _bone_vectors(rig)
                values.append({"upper_arm_deg": math.degrees(Vector(origin["upper_arm_fk.R"]).angle(Vector(current["upper_arm_fk.R"]))),
                               "forearm_deg": math.degrees(Vector(origin["forearm_fk.R"]).angle(Vector(current["forearm_fk.R"]))),
                               "hand_deg": math.degrees(Vector(origin["hand_fk.R"]).angle(Vector(current["hand_fk.R"]))),
                               "wrist_drift_m": float(np.linalg.norm(current["wrist"]-origin["wrist"]))})
            observations[control][label] = values
            bone.rotation_quaternion = Quaternion((1,0,0), 0)
    shoulder_axis = max(("X", "Z"), key=lambda a: sum(v["upper_arm_deg"] for v in observations["upper_arm_fk.R"][a]))
    elbow_axis = max(("X", "Z"), key=lambda a: sum(v["forearm_deg"] for v in observations["forearm_fk.R"][a]))
    pronation_axis = max(axes, key=lambda a: sum(v["hand_deg"]-v["forearm_deg"] for v in observations["forearm_fk.R"][a]))
    AXES.update(shoulder=axes[shoulder_axis], elbow=axes[elbow_axis], pronation=axes[pronation_axis])
    _set_pose(rig, {"shoulder": 0, "elbow": 0, "pronation": 0, "driver_twist": 0, "driver_swing": 0})
    return {"perturbation_deg": 5, "local_axes": {k:list(v) for k,v in AXES.items()}, "observations": observations,
            "legacy_driver_inputs": {"shoulder.R ROT_X": "driver_twist", "shoulder.R ROT_Y": "driver_swing"}}


def _evaluated_surface(body):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = body.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        vertices = _coords(mesh)
        matrix = np.asarray(body.matrix_world.to_3x3(), dtype=float)
        vertices = vertices @ matrix.T + np.asarray(body.matrix_world.translation)
        polygons = [tuple(p.vertices) for p in mesh.polygons]
        edges = np.asarray([tuple(e.vertices) for e in mesh.edges], dtype=np.int64)
        return vertices, polygons, edges
    finally:
        evaluated.to_mesh_clear()


def _section_metrics(vertices, center, axis, band=0.008):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    delta = vertices - center
    along = delta @ axis
    selected = delta[np.abs(along) <= band]
    if len(selected) < 3:
        return {"area_m2": 0.0, "depth_m": 0.0, "width_m": 0.0, "samples": len(selected)}
    helper = np.array([1., 0., 0.]) if abs(axis[0]) < 0.8 else np.array([0., 1., 0.])
    u = np.cross(axis, helper); u /= np.linalg.norm(u)
    v = np.cross(axis, u); v /= np.linalg.norm(v)
    xy = np.column_stack((selected @ u, selected @ v))
    ordered = sorted(set(map(tuple, xy.tolist())))
    def cross(o, a, b): return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    lo, hi = [], []
    for p in ordered:
        while len(lo) > 1 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(ordered):
        while len(hi) > 1 and cross(hi[-2], hi[-1], p) <= 0: hi.pop()
        hi.append(p)
    hull = np.asarray(lo[:-1]+hi[:-1])
    area = .5*abs(np.dot(hull[:,0],np.roll(hull[:,1],-1))-np.dot(hull[:,1],np.roll(hull[:,0],-1)))
    return {"area_m2": float(area), "depth_m": float(np.ptp(xy[:,0])),
            "width_m": float(np.ptp(xy[:,1])), "samples": int(len(selected))}


def _angle(a, b):
    a, b = Vector(a).normalized(), Vector(b).normalized()
    return math.degrees(a.angle(b))


def _metrics(body, rig, rest_wrist, rest_edge_lengths, arm_indices):
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_rig = rig.evaluated_get(depsgraph)
    upper = eval_rig.pose.bones["upper_arm_fk.R"]
    fore = eval_rig.pose.bones["forearm_fk.R"]
    hand = eval_rig.pose.bones["hand_fk.R"]
    world = rig.matrix_world
    upper_head = np.asarray(world @ upper.head, dtype=float)
    elbow = np.asarray(world @ fore.head, dtype=float)
    wrist = np.asarray(world @ hand.head, dtype=float)
    upper_tail = np.asarray(world @ upper.tail, dtype=float)
    fore_tail = np.asarray(world @ fore.tail, dtype=float)
    vertices, polygons, edges = _evaluated_surface(body)
    indices = np.asarray(arm_indices, dtype=np.int64)
    arm_vertices = vertices[indices]
    arm_edges = edges[np.isin(edges[:,0], indices) & np.isin(edges[:,1], indices)]
    if len(arm_edges):
        rest_len = np.asarray([rest_edge_lengths.get((int(a), int(b)), rest_edge_lengths.get((int(b), int(a)), 0.0))
                               for a, b in arm_edges], dtype=float)
        posed_len = np.linalg.norm(vertices[arm_edges[:,0]] - vertices[arm_edges[:,1]], axis=1)
        ratios = posed_len / np.maximum(rest_len, 1e-12)
    else:
        ratios = np.array([1.])
    elbow_angle = _angle(upper_head-elbow, fore_tail-elbow)
    sec = _section_metrics(arm_vertices, elbow, fore_tail-elbow)
    arm_vertex_set = set(map(int, indices))
    arm_faces = [face for face in polygons if all(int(vertex) in arm_vertex_set for vertex in face)]
    crease = _local_crease_angles(vertices, arm_faces, elbow, radius=0.035)
    return {
        "wrist_x": float(wrist[0]), "wrist_y": float(wrist[1]), "wrist_z": float(wrist[2]),
        "wrist_drift_m": float(np.linalg.norm(wrist-rest_wrist)),
        "elbow_bend_deg": float(180.0-elbow_angle),
        "upper_length_m": float(np.linalg.norm(upper_tail-upper_head)),
        "forearm_length_m": float(np.linalg.norm(fore_tail-elbow)),
        "edge_stretch_p95": float(np.percentile(ratios,95)),
        "edge_stretch_max": float(np.max(ratios)),
        "section_area_m2": sec["area_m2"], "section_depth_m": sec["depth_m"],
        "section_width_m": sec["width_m"], "section_samples": sec["samples"],
        "elbow_crease_mean_deg": float(np.mean(crease)) if len(crease) else 0.0,
        "elbow_crease_p95_deg": float(np.percentile(crease, 95)) if len(crease) else 0.0,
        "elbow_crease_max_deg": float(np.max(crease)) if len(crease) else 0.0,
        "elbow_crease_edge_count": int(len(crease)),
        "arm_vertices": int(len(indices)),
        "self_intersection_pairs": _self_intersections(vertices, polygons, indices),
    }


def _self_intersections(vertices, polygons, indices):
    # BVH reports triangle candidate intersections. Shared-vertex pairs are excluded.
    selected_vertices = set(map(int, indices))
    poly_ids = [i for i,p in enumerate(polygons) if all(v in selected_vertices for v in p)]
    if not poly_ids:
        return 0
    faces = [polygons[i] for i in poly_ids]
    tree = BVHTree.FromPolygons([Vector(v) for v in vertices], faces, all_triangles=False, epsilon=0.0)
    if tree is None:
        return 0
    candidates = tree.overlap(tree)
    count = 0
    for a, b in candidates:
        if a >= b:
            continue
        if set(faces[a]).isdisjoint(faces[b]):
            count += 1
    return count


def _set_corrective_keys(body, mode, saved_values):
    blocks = body.data.shape_keys.key_blocks
    fold_names = ("CommanderV7.positive.R", "CommanderV7.negative.R",
                  "CommanderV8.Alpha075.positive.R", "CommanderV8.Alpha075.negative.R")
    drivers = body.data.shape_keys.animation_data.drivers
    for name in fold_names + ("V18_FIELD_TRIAL",):
        if name not in blocks:
            raise RuntimeError("required t06 correction key missing: " + name)
    for name in fold_names:
        path = f'key_blocks["{name}"].value'
        driver = next((d for d in drivers if d.data_path == path), None)
        if driver is None:
            raise RuntimeError("pose-driven legacy corrective has no driver: " + name)
        driver.mute = mode == "A_neutral_no_fold"
        if driver.mute:
            blocks[name].value = 0.0
    blocks["V18_FIELD_TRIAL"].value = (0.0 if mode == "A_neutral_no_fold" or mode == "B_legacy_fold"
                                        else saved_values["V18_FIELD_TRIAL"])
    bpy.context.view_layer.update()


def _render_setup(scene, body, output):
    # Keep the real rig and material geometry; isolate the body on a neutral gray world.
    body.hide_render = False
    body.hide_set(False)
    for obj in scene.objects:
        if obj.type == "MESH" and obj != body:
            obj.hide_render = True
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.56, 0.56, 0.56)
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_type = "BOTH"
    scene.display.shading.background_type = "WORLD"
    scene.world.color = (0.08, 0.08, 0.08)
    scene.render.resolution_x = 800
    scene.render.resolution_y = 800
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    camera = scene.camera
    direction = camera.rotation_euler.to_quaternion() @ Vector((0, 0, -1))
    armature = bpy.data.objects[RIG_NAME]
    rest_target = (armature.matrix_world @ armature.pose.bones["upper_arm_fk.R"].head +
                   armature.matrix_world @ armature.pose.bones["forearm_fk.R"].head +
                   armature.matrix_world @ armature.pose.bones["hand_fk.R"].head) / 3
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 1.25
    camera.location = rest_target - direction.normalized() * 3.0
    camera.rotation_euler = (rest_target - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(output)


def run(source, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    body, rig = bpy.data.objects.get(BODY_NAME), bpy.data.objects.get(RIG_NAME)
    if body is None or rig is None:
        raise RuntimeError("Commander body or native rig not found")
    keys = body.data.shape_keys.key_blocks
    required = set(sum((list(v) for v in VARIANTS.values()), []))
    missing = required.difference(keys.keys())
    if missing:
        raise RuntimeError("source does not contain t06 variant keys: " + repr(sorted(missing)))

    # Capture the exact loaded C state before importing metric/corrective helpers or ablations.
    fold_names = ("CommanderV7.positive.R", "CommanderV7.negative.R",
                  "CommanderV8.Alpha075.positive.R", "CommanderV8.Alpha075.negative.R",
                  "V18_FIELD_TRIAL")
    saved_values = {name: float(keys[name].value) for name in fold_names}
    subdivision = next((m for m in body.modifiers if m.name == "Final skin subdivision"), None)
    if subdivision is None:
        raise RuntimeError("expected final skin subdivision modifier missing")
    subdivision.show_viewport = False
    for modifier in body.modifiers:
        if modifier.type == "MASK":
            modifier.show_viewport = False
    bpy.context.view_layer.update()
    baseline_vertices, _, _ = _evaluated_surface(body)
    baseline_surface_sha256 = __import__("hashlib").sha256(baseline_vertices.tobytes()).hexdigest()
    global _local_crease_angles
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.joint_lab.metrics import local_crease_angles as _local_crease_angles
    original_path = Path(source).resolve()
    baseline_path = output / "t06_reopen_baseline.blend"
    __import__("shutil").copy2(original_path, baseline_path)
    if __import__("hashlib").sha256(baseline_path.read_bytes()).hexdigest() != __import__("hashlib").sha256(original_path.read_bytes()).hexdigest():
        raise RuntimeError("reopened baseline copy does not match requested source bytes")
    rest_vertices, _, rest_edges = _evaluated_surface(body)
    # Sparse edge-length lookup avoids a quadratic vertex-by-vertex matrix.
    rest_edge_len = {}
    for edge in body.data.edges:
        a, b = edge.vertices
        local_edge = body.data.vertices[a].co-body.data.vertices[b].co
        d = float((body.matrix_world.to_3x3() @ local_edge).length)
        rest_edge_len[a,b] = rest_edge_len[b,a] = d
    groups = {g.name: g.index for g in body.vertex_groups}
    arm_group_ids = [groups[n] for n in ("DEF-upper_arm.R", "DEF-upper_arm.R.001", "DEF-forearm.R", "DEF-forearm.R.001") if n in groups]
    arm_indices = sorted({v.index for v in body.data.vertices if any(g.group in arm_group_ids and g.weight > .02 for g in v.groups)})
    if not arm_indices:
        raise RuntimeError("no right-arm deform-weight vertices selected")
    centerline_modifier_present = any(m.type == "NODES" and m.node_group and
                                      "centre-line" in m.name.lower() for m in body.modifiers)

    scene = bpy.context.scene
    if scene.camera is None:
        raise RuntimeError("source scene has no camera for matched clay renders")
    _render_setup(scene, body, output)
    with open(output / "baseline.json", "w") as f:
        json.dump({"source": str(source), "reopened_baseline": str(baseline_path),
                   "source_sha256": __import__("hashlib").sha256(original_path.read_bytes()).hexdigest(),
                   "surface_sha256_before_ablation": baseline_surface_sha256,
                   "saved_key_values": saved_values,
                   "baseline_pose": "freshly loaded source pose channels and saved corrective values"}, f, indent=2)

    calibration = _calibrate_axes(rig)
    rows = []
    rendered = []
    for variant in VARIANTS:
        _set_corrective_keys(body, variant, saved_values)
        _set_pose(rig, {"shoulder": 0, "elbow": 0, "pronation": 0})
        rest_wrist = np.asarray(rig.matrix_world @ rig.pose.bones["hand_fk.R"].head, dtype=float)
        for frame_index, motion in enumerate(MOTIONS):
            _set_pose(rig, motion)
            # Driver outputs are logged to prove the selected channel actually activates them.
            metrics = _metrics(body, rig, rest_wrist, rest_edge_len, arm_indices)
            metrics["legacy_v7_value"] = float(body.data.shape_keys.key_blocks["CommanderV7.positive.R"].value + body.data.shape_keys.key_blocks["CommanderV7.negative.R"].value)
            metrics["legacy_v8_value"] = float(body.data.shape_keys.key_blocks["CommanderV8.Alpha075.positive.R"].value + body.data.shape_keys.key_blocks["CommanderV8.Alpha075.negative.R"].value)
            metrics["v18_field_value"] = float(body.data.shape_keys.key_blocks["V18_FIELD_TRIAL"].value)
            row = {"variant": variant, "motion": motion["name"], **motion, **metrics}

            rows.append(row)
            if motion["name"] in ("neutral", "open_bend_65", "fold_target", "fold_mid_release", "release"):
                render_file = output / f"{variant}__{motion['name']}.png"
                scene.render.filepath = str(render_file)
                bpy.ops.render.render(write_still=True)
                rendered.append(str(render_file))
        # Unset keys before the next matched setup. Pose channels are set per frame.

    with open(output / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with open(output / "experiment.json", "w") as f:
        json.dump({"source": str(source), "source_sha256": __import__("hashlib").sha256(Path(source).read_bytes()).hexdigest(),
                   "variant_keys": {k:list(v) for k,v in VARIANTS.items()}, "motions": list(MOTIONS),
                   "axis_calibration": calibration,
                   "centerline_geometry_nodes_present": centerline_modifier_present,
                   "centerline_status": "missing from requested source body modifier stack" if not centerline_modifier_present else "present",
                   "renders": rendered, "arm_deform_groups": ["DEF-upper_arm.R", "DEF-upper_arm.R.001", "DEF-forearm.R", "DEF-forearm.R.001"],
                   "definitions": {"wrist_drift": "Euclidean world-space wrist FK head displacement from neutral, metres",
                                   "cross_section": "convex hull of arm-weight vertices within 8 mm of elbow plane; projected into orthogonal local limb frame; area and extents in m/m^2",
                                   "edge_stretch": "posed/rest edge length ratio for selected arm edges; 95th percentile and maximum",
                                   "elbow_crease": "dihedral angles between two incident nondegenerate arm-weight polygons within 35 mm of evaluated elbow center; Newell normals",
                                   "self_intersections": "BVH triangle candidate pairs within arm-weight polygons; shared-vertex pairs excluded"}}, f, indent=2)

    # Restore neutral controls and all corrective keys before exiting; source itself is untouched.
    for name in required:
        keys[name].value = 0.0
    _set_pose(rig, {"shoulder": 0, "elbow": 0, "pronation": 0})
    print("JOINT_LAB_DONE", output, len(rows), "rows", len(rendered), "renders")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(args) != 2:
        raise SystemExit("expected: -- source.blend output_dir")
    run(args[0], args[1])
