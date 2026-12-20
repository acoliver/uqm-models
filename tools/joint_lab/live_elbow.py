"""Build and render a live pose-tapered correction on the visible Commander skin."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np





def rotation_driver_spec(bone_name, transform_type, start_degrees, peak_degrees, end_degrees, variable_name="a"):
    """Describe a compact symmetric bump driven by a native local rotation."""
    if not bone_name or transform_type not in {"ROT_X", "ROT_Y", "ROT_Z"}:
        raise ValueError("a bone name and local rotation channel are required")
    values = tuple(float(value) for value in (start_degrees, peak_degrees, end_degrees))
    if not all(math.isfinite(value) for value in values) or not values[0] < values[1] < values[2]:
        raise ValueError("rotation range must be finite and strictly increasing")
    if not math.isclose(values[1] - values[0], values[2] - values[1], rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("native rotation bump requires symmetric support around its peak")
    center = math.radians(values[1])
    radius = math.radians(values[1] - values[0])
    expression = f"max(0.0,1.0-(({variable_name}-{center:.9g})/{radius:.9g})**2)**2"
    return {"variable_type": "TRANSFORMS", "transform_type": transform_type,
            "transform_space": "LOCAL_SPACE", "bone_target": bone_name,
            "start_degrees": values[0], "peak_degrees": values[1], "end_degrees": values[2],
            "expression": expression}


def _add_transform_driver(driver, rig, variable_name, spec):
    variable = driver.variables.new()
    variable.name = variable_name
    variable.type = spec["variable_type"]
    target = variable.targets[0]
    target.id = rig
    target.bone_target = spec["bone_target"]
    target.transform_type = spec["transform_type"]
    target.transform_space = spec["transform_space"]

def _world_geometry(body):
    import bpy
    bpy.context.view_layer.update()
    evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        vertices = np.asarray([tuple(v.co) for v in mesh.vertices], dtype=np.float64)
        matrix = np.asarray(body.matrix_world.to_3x3(), dtype=np.float64)
        vertices = vertices @ matrix.T + np.asarray(body.matrix_world.translation, dtype=np.float64)
        edges = np.asarray([tuple(e.vertices) for e in mesh.edges], dtype=np.int64)
        faces = [tuple(p.vertices) for p in mesh.polygons]
        return vertices, edges, faces
    finally:
        evaluated.to_mesh_clear()


def _world_vertices(body):
    return _world_geometry(body)[0]


def _pose(rig, shoulder, elbow, forearm):
    for name in ("upper_arm_fk.R", "forearm_fk.R", "hand_fk.R"):
        pb = rig.pose.bones[name]
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
    rig.pose.bones["upper_arm_fk.R"].rotation_euler[0] = math.radians(shoulder)
    rig.pose.bones["forearm_fk.R"].rotation_euler = (math.radians(elbow), math.radians(forearm), 0.0)


def _add_live_multiplier(body, rig):
    """Add a compact pose-driven elbow volume key to the production-skin copy."""
    from mathutils import Vector
    blocks = body.data.shape_keys.key_blocks if body.data.shape_keys else None
    if blocks is None or "Basis" not in blocks:
        raise RuntimeError("visible skin duplicate has no Basis shape key")
    basis = blocks["Basis"]
    key_data = body.data.shape_keys
    corrective = body.shape_key_add(name="LIVE elbow volume | pose tapered", from_mix=False)
    corrective.relative_key = basis
    bone = rig.data.bones.get("forearm_fk.R")
    if bone is None:
        raise RuntimeError("right forearm rest bone missing")
    center = body.matrix_world.inverted() @ (rig.matrix_world @ Vector(bone.head_local))
    axis = body.matrix_world.inverted().to_3x3() @ (rig.matrix_world.to_3x3() @ bone.vector)
    axis.normalize()
    group_ids = {group.name: group.index for group in body.vertex_groups}
    arm_ids = {group_ids[name] for name in ("DEF-upper_arm.R", "DEF-upper_arm.R.001", "DEF-forearm.R", "DEF-forearm.R.001") if name in group_ids}
    changed = 0
    for vertex in body.data.vertices:
        weight = sum(group.weight for group in vertex.groups if group.group in arm_ids)
        if weight <= 0.01:
            continue
        delta = Vector(vertex.co) - center
        axial = delta.dot(axis)
        radial = delta - axial * axis
        distance = radial.length
        if distance <= 1e-6 or abs(axial) > 0.095:
            continue
        influence = math.exp(-0.5 * (distance / 0.075) ** 2 - 0.5 * (axial / 0.07) ** 2)
        point = vertex.co + radial.normalized() * (0.006 * min(1.0, weight) * influence)
        corrective.data[vertex.index].co = point
        changed += 1
    driver = key_data.driver_add(f'key_blocks["{corrective.name}"].value').driver
    driver.type = "SCRIPTED"
    channels = (
        rotation_driver_spec("upper_arm_fk.R", "ROT_X", 0.0, 75.0, 150.0, "a"),
        rotation_driver_spec("forearm_fk.R", "ROT_X", 0.0, 125.0, 250.0, "b"),
        rotation_driver_spec("forearm_fk.R", "ROT_Y", 0.0, 20.0, 40.0, "c"),
    )
    for name, spec in zip(("a", "b", "c"), channels):
        _add_transform_driver(driver, rig, name, spec)
    driver.expression = "*".join(f"({spec['expression']})" for spec in channels)
    return {"shape_key":corrective.name,"driver_path":f'key_blocks["{corrective.name}"].value',
            "driver_expression":driver.expression,"changed_vertices":changed,"max_rest_delta_m":0.006,
            "native_transform_variables":[{k:spec[k] for k in ("bone_target","transform_type","transform_space",
                                                               "start_degrees","peak_degrees","end_degrees")}
                                           for spec in channels]}


def _surface_guard(body, rig, baseline):
    from mathutils import Vector
    vertices, edges, faces = _world_geometry(body)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    posed = rig.evaluated_get(depsgraph)
    forearm = posed.pose.bones["forearm_fk.R"]
    elbow = np.asarray(rig.matrix_world @ forearm.head, dtype=float)
    axis = np.asarray(rig.matrix_world.to_3x3() @ (forearm.tail - forearm.head), dtype=float)
    axis /= max(np.linalg.norm(axis), 1e-12)
    delta = vertices - elbow
    axial = delta @ axis
    radial = delta - axial[:, None] * axis
    local = (np.abs(axial) <= 0.008) & (np.linalg.norm(radial, axis=1) <= 0.10)
    points = radial[local]
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, helper)
    u /= max(np.linalg.norm(u), 1e-12)
    v = np.cross(axis, u)
    xy = np.column_stack((points @ u, points @ v)) if len(points) else np.empty((0, 2))
    width = float(np.ptp(xy[:, 0])) if len(points) else 0.0
    depth = float(np.ptp(xy[:, 1])) if len(points) else 0.0

    base_vertices, base_edges, base_elbow = baseline
    if len(edges) != len(base_edges) or not np.array_equal(edges, base_edges) or len(vertices) != len(base_vertices):
        stretch_p95 = stretch_max = None
    else:
        midpoints = (base_vertices[edges[:, 0]] + base_vertices[edges[:, 1]]) * 0.5
        nearby = np.linalg.norm(midpoints - base_elbow, axis=1) <= 0.10
        selected = edges[nearby]
        rest_lengths = np.linalg.norm(base_vertices[selected[:, 0]] - base_vertices[selected[:, 1]], axis=1)
        posed_lengths = np.linalg.norm(vertices[selected[:, 0]] - vertices[selected[:, 1]], axis=1)
        valid = rest_lengths > np.finfo(float).eps
        ratios = posed_lengths[valid] / rest_lengths[valid]
        stretch_p95 = float(np.percentile(ratios, 95)) if len(ratios) else None
        stretch_max = float(np.max(ratios)) if len(ratios) else None

    return {"evaluated_vertex_count": int(len(vertices)), "evaluated_edge_count": int(len(edges)),
            "elbow_world_m": elbow.tolist(), "elbow_section_width_m": width,
            "elbow_section_depth_m": depth, "elbow_section_samples": int(len(points)),
            "elbow_edge_stretch_p95_from_held": stretch_p95, "elbow_edge_stretch_max_from_held": stretch_max,
            "local_surface_intersection_pairs": None,
            "surface_guard_note":"edge ratios use the identical final-evaluated topology against each variant's held pose; intersection count not evaluated"}


def run(source, output):
    import bpy
    source, output = Path(source).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.joint_lab.experiment import _render_setup

    skin = bpy.data.objects.get("Commander.NeckV3.Body.NOT_DELIVERABLE")
    rig = bpy.data.objects.get("Commander.NativeRig")
    if skin is None or rig is None or skin.hide_render:
        raise RuntimeError("the visible production Commander.NeckV3.Body.NOT_DELIVERABLE skin or rig is missing")
    if not any(m.type == "NODES" and "centre-line" in m.name.lower() for m in skin.modifiers):
        raise RuntimeError("expected production centre-line modifier missing")
    subd = next((m for m in skin.modifiers if m.name == "Final skin subdivision"), None)
    if subd is None or not subd.show_render:
        raise RuntimeError("final rendered skin subdivision is not enabled")

    variants = {}
    for name in ("disabled", "t06_existing", "live"):
        obj = skin.copy()
        obj.data = skin.data.copy()
        obj.name = f"LIVE A/B | {name}"
        bpy.context.collection.objects.link(obj)
        obj.hide_render = False
        obj.hide_set(False)
        variants[name] = obj
    disabled_centerline = next(m for m in variants["disabled"].modifiers if "centre-line" in m.name.lower())
    disabled_centerline.show_render = False
    disabled_centerline.show_viewport = False
    live_setup = _add_live_multiplier(variants["live"], rig)

    skin.hide_render = True
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and obj not in variants.values():
            obj.hide_render = True
    scene = bpy.context.scene
    _render_setup(scene, variants["t06_existing"], output)
    scene.render.resolution_x = 960
    scene.render.resolution_y = 720
    motions = [
        {"name":"held", "shoulder":0.0,"elbow":0.0,"forearm":0.0},
        {"name":"fold_target", "shoulder":75.0,"elbow":125.0,"forearm":20.0},
        {"name":"perturbed_intermediate", "shoulder":42.0,"elbow":93.0,"forearm":13.0},
        {"name":"release", "shoulder":10.0,"elbow":20.0,"forearm":0.0},
    ]
    _pose(rig, 0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    held_elbow = np.asarray(rig.matrix_world @ rig.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose.bones["forearm_fk.R"].head, dtype=float)
    baselines = {name: (*_world_geometry(obj)[:2], held_elbow.copy()) for name, obj in variants.items()}
    rows, rendered, coords = [], [], {}
    for motion in motions:
        _pose(rig, motion["shoulder"], motion["elbow"], motion["forearm"])
        bpy.context.view_layer.update()
        strength = float(variants["live"].data.shape_keys.key_blocks["LIVE elbow volume | pose tapered"].value)
        for name, obj in variants.items():
            for variant_obj in variants.values():
                variant_obj.hide_render = variant_obj != obj
            bpy.context.view_layer.update()
            vertices = _world_vertices(obj)
            coords[(motion["name"],name)] = vertices
            base = coords.get((motion["name"],"t06_existing"), vertices)
            metric = _surface_guard(obj, rig, baselines[name])
            metric.update({"variant":name,"motion":motion["name"],"driver_strength":strength if name == "live" else None,
                           "max_vertex_delta_vs_t06_m":float(np.linalg.norm(vertices-base,axis=1).max()),
                           "rms_vertex_delta_vs_t06_m":float(np.sqrt(np.mean(np.sum((vertices-base)**2,axis=1))))})
            rows.append(metric)
            path = output / f"{name}__{motion['name']}.png"
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            rendered.append(str(path))
        reference = coords[(motion["name"], "t06_existing")]
        for row in rows[-3:]:
            posed = coords[(motion["name"], row["variant"])]
            delta = posed - reference
            row["max_vertex_delta_vs_t06_m"] = float(np.linalg.norm(delta, axis=1).max())
            row["rms_vertex_delta_vs_t06_m"] = float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))
    fold = next(m for m in motions if m["name"] == "fold_target")
    _pose(rig, fold["shoulder"], fold["elbow"], fold["forearm"])
    for name, obj in variants.items():
        obj.hide_render = name != "live"
    bpy.context.view_layer.update()
    scene.render.filepath = str(output / "live_elbow_project.png")
    blend_path = output / "live_elbow_ab.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), compress=True)
    with (output/"evidence.json").open("w") as f:
        json.dump({"source":str(source),"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
                   "visible_skin":skin.name,"visible_skin_source_hide_render":False,
                   "final_subdivision":subd.name,"original_modifier_stack":[m.name for m in skin.modifiers],
                   "variants":{k:{"object":v.name,"modifier_stack":[m.name for m in v.modifiers]} for k,v in variants.items()},
                   "live_driver":{**live_setup,
                                  "controls":"pose-bone rotations only; three TRANSFORMS driver variables in LOCAL_SPACE",
                                  "calibrated_held":{"shoulder":0,"elbow":0,"forearm":0},"fold_target":{"shoulder":75,"elbow":125,"forearm":20},
                                  "activation":"product of symmetric compact quartic rotation bumps; recorded driver_strength is evaluated shape-key value"},
                   "motions":motions,"comparison_renders":rendered,"blend_file":str(blend_path),"measurements":rows,
                   "limitations":"Elbow section and edge guards use final evaluated skin coordinates. Local intersection pairs and hand-to-torso collision distances were not evaluated; no claim of anatomical fidelity."},f,indent=2)
    print("LIVE_ELBOW_AB_DONE",output,"renders",len(rendered))


if __name__ == "__main__":
    import bpy
    args=sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
    if len(args)!=2: raise SystemExit("expected -- source.blend output_dir")
    run(*args)
