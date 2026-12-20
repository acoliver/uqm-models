"""Build a fresh MPFB body, named rig and pose study with Blender 4.5.

Run with BLENDER_USER_RESOURCES set to the local MPFB installation:
  blender -b --python-exit-code 1 -P tools/human_body/build.py -- config.json output-dir
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)
os.environ["BUILD_HUMAN_NO_MAIN"] = "1"
import build_human as template
from human_body import (Camera, ProjectedSegmentView, deform_proportions, fit_arm_to_image_plane,
                        fit_landmark_pose as template_fit_pose, fit_projected_proportions,
                        solve_arm_observations, swing_point_to_segment_surface, torso_plane_point,
                        twist_swing_alignment,
                        validate_pose_controls)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def material_clay(obj):
    mat = bpy.data.materials.new("Human Study | neutral clay")
    mat.diffuse_color = (0.36, 0.39, 0.43, 1.0)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.36, 0.39, 0.43, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.82
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def setup_camera(scene, height, center_z=None, ortho_scale=None, yaw=0.0):
    data = bpy.data.cameras.new("Study Camera")
    camera = bpy.data.objects.new("Study Camera", data)
    scene.collection.objects.link(camera)
    center_z = height * 0.51 if center_z is None else float(center_z)
    distance = 4.5
    camera.location = (math.sin(yaw) * distance, -math.cos(yaw) * distance, center_z)
    target = Vector((0.0, 0.0, center_z))
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    data.type = "ORTHO"
    data.ortho_scale = height * 1.28 if ortho_scale is None else float(ortho_scale)
    scene.camera = camera
    return camera


def add_lights(scene, height):
    for name, location, power, size in (
        ("Key", (-3.0, -4.0, height * 1.35), 650, 4.0),
        ("Fill", (3.5, -2.0, height * .8), 350, 3.0),
        ("Rim", (0.0, 2.0, height * 1.1), 450, 2.5),
    ):
        data = bpy.data.lights.new(name, "AREA")
        data.energy, data.shape, data.size = power, "DISK", size
        obj = bpy.data.objects.new(name, data)
        obj.location = location
        scene.collection.objects.link(obj)
        obj.rotation_euler = (Vector((0, 0, height * .5)) - obj.location).to_track_quat("-Z", "Y").to_euler()


def apply_pose(rig, controls):
    for bone_name, euler in controls.items():
        if bone_name not in rig.pose.bones:
            raise ValueError("unknown rig bone: " + bone_name)
        if len(euler) != 3:
            raise ValueError("pose values must be XYZ radians: " + bone_name)
        bone = rig.pose.bones[bone_name]
        bone.rotation_mode = "XYZ"
        bone.rotation_euler = tuple(float(v) for v in euler)



def vertex_group_weights(mesh, group_name, protected_group=None):
    groups = {group.name: group.index for group in mesh.vertex_groups}
    if group_name not in groups:
        raise RuntimeError("MPFB mesh is missing deform group " + group_name)
    protected = groups.get(protected_group) if protected_group else None
    weights = []
    for vertex in mesh.data.vertices:
        values = {item.group: item.weight for item in vertex.groups}
        weight = values.get(groups[group_name], 0.0)
        if protected is not None:
            weight *= 1.0 - values.get(protected, 0.0)
        weights.append(weight)
    return weights


def apply_rest_proportions(body, rig, lengths):
    """Apply fitted segment fields to the skin and matching connected rest joints."""
    segments = (("shoulder_elbow", "upperarm", "hand"), ("elbow_wrist", "lowerarm", "hand"),
                ("hip_knee", "thigh", None), ("knee_ankle", "calf", None))
    records, destinations = [], {}
    for side in ("l", "r"):
        downstream = Vector((0, 0, 0))
        for fit_name, stem, protected_stem in segments:
            if fit_name not in lengths:
                continue
            name = stem + "_" + side
            bone = rig.data.bones.get(name)
            if bone is None:
                raise RuntimeError("MPFB game_engine rig is missing " + name)
            head, tail = bone.head_local.copy(), bone.tail_local.copy()
            target_head = head + downstream
            target_tail = target_head + (tail - head).normalized() * float(lengths[fit_name])
            protected = protected_stem + "_" + side if protected_stem else None
            records.append({"head": tuple(head), "tail": tuple(tail), "target_length": float(lengths[fit_name]),
                            "target_head": tuple(target_head), "target_tail": tuple(target_tail),
                            "weights": vertex_group_weights(body, name, protected)})
            destinations[name] = (target_head, target_tail)
            downstream = target_tail - tail
    body_to_rig = rig.matrix_world.inverted() @ body.matrix_world
    rig_to_body = body.matrix_world.inverted() @ rig.matrix_world
    points = np.asarray([tuple(body_to_rig @ vertex.co) for vertex in body.data.vertices], dtype=float)
    fitted = deform_proportions(points, records)
    for vertex, point in zip(body.data.vertices, fitted):
        vertex.co = rig_to_body @ Vector(point)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    edit = rig.data.edit_bones
    for side in ("l", "r"):
        for stem in ("upperarm", "lowerarm", "thigh", "calf"):
            name = stem + "_" + side
            if name not in destinations:
                continue
            bone = edit[name]
            old_tail = rig.data.bones[name].tail_local.copy()
            head, tail = destinations[name]
            bone.head, bone.tail = head, tail
            for child in bone.children:
                if (child.head - old_tail).length < 1e-5 or child.use_connect:
                    offset = tail - old_tail
                    child.head = tail
                    child.tail += offset
    bpy.ops.object.mode_set(mode="OBJECT")
    body.data.update()
    segment_report = {name: {"head": list(map(float, head)), "tail": list(map(float, tail)),
                             "length_m": float((tail - head).length)} for name, (head, tail) in destinations.items()}
    displacement = np.linalg.norm(fitted - points, axis=1)
    return {"segments": segment_report,
            "changed_vertices": int(np.count_nonzero(displacement > 1e-8)),
            "max_vertex_displacement_m": float(displacement.max(initial=0.0))}

def render(scene, filepath, frame):
    scene.frame_set(frame)
    scene.render.filepath = filepath
    bpy.ops.render.render(write_still=True)


def calibrate_joint_axes(rig):
    """Express hinge, swing and axial-twist axes in each fitted bone's local frame."""
    calibration = {}
    for side in ("l", "r"):
        upper = rig.data.bones["upperarm_" + side]
        lower = rig.data.bones["lowerarm_" + side]
        upper_axis = (upper.tail_local - upper.head_local).normalized()
        lower_axis = (lower.tail_local - lower.head_local).normalized()
        hinge_world = upper_axis.cross(lower_axis)
        if hinge_world.length < 1e-6:
            hinge_world = Vector((1.0 if side == "l" else -1.0, 0.0, 0.0))
        hinge_world.normalize()
        upper_local = upper.matrix_local.to_3x3().inverted()
        lower_local = lower.matrix_local.to_3x3().inverted()
        calibration[side] = {
            "shoulder_flexion_axis_local": list(upper_local @ Vector((0.0, -1.0, 0.0))),
            "shoulder_abduction_axis_local": list(upper_local @ Vector((1.0 if side == "l" else -1.0, 0.0, 0.0))),
            "elbow_hinge_axis_local": list(lower_local @ hinge_world),
            "forearm_twist_axis_local": [0.0, 1.0, 0.0],
            "segment_lengths_m": {"upperarm": upper.length, "lowerarm": lower.length},
            "exploratory_ranges_radians": {"shoulder_swing": [-1.2, 1.2],
                                            "elbow_flexion": [0.0, 2.3],
                                            "forearm_twist": [-1.0, 1.0]},
            "range_status": "axis-calibrated from this rest rig; ranges are exploratory and not collision/anatomy certified"}
    return calibration


def _aim_arm_chain(rig, side, solved):
    """Aim upper/lower arm bones from rest so repeated solves stay path independent."""
    upper = rig.pose.bones["upperarm_" + side]
    lower = rig.pose.bones["lowerarm_" + side]
    for bone in (upper, lower):
        bone.rotation_mode = "XYZ"
        bone.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    for bone, target in ((upper, Vector(solved["elbow"]) - Vector(solved["shoulder"])),
                         (lower, Vector(solved["wrist"]) - Vector(solved["elbow"]))):
        current = bone.tail - bone.head
        if current.length < 1e-8 or target.length < 1e-8:
            raise ValueError("degenerate arm segment in reference pose: " + bone.name)
        delta = current.normalized().rotation_difference(target.normalized())
        matrix = bone.matrix.copy()
        aimed = delta.to_matrix().to_4x4() @ matrix
        aimed.translation = matrix.translation
        bone.matrix = aimed
        bpy.context.view_layer.update()


def apply_reference_arms(body, rig, arm_specs, lengths):
    """Solve configured body-local arm landmarks and aim the matching rig chains.

    Image-landmark arms with ``contacts`` on another arm are coupled: every
    arm is first solved without contacts, then re-solved ``contact_passes``
    times against the currently posed target bones.
    """
    for side in arm_specs:
        if side not in ("l", "r"):
            raise ValueError("reference arm keys must be rig sides 'l' or 'r'")
    contact_passes = max([int(spec["image_landmarks"].get("contact_passes", 2))
                          for spec in arm_specs.values()
                          if spec.get("image_landmarks", {}).get("contacts")] or [0])
    transform = rig.matrix_world.inverted() @ body.matrix_world
    solved_by_side, fits = {}, {}
    for pass_index in range(1 + contact_passes):
        for side, spec in arm_specs.items():
            upper_rest = rig.data.bones["upperarm_" + side]
            lower_rest = rig.data.bones["lowerarm_" + side]
            shoulder = transform @ upper_rest.head_local
            observations = spec.get("observations", {})
            image_fit = None
            if "image_landmarks" in spec:
                observations, image_fit = image_landmark_observations(
                    rig, transform, spec, list(shoulder), lengths, use_contacts=pass_index > 0)
            solved_by_side[side] = solve_arm_observations(
                shoulder=list(shoulder), observations=observations,
                upper_length=float(lengths["shoulder_elbow"]),
                forearm_length=float(lengths["elbow_wrist"]),
                rest_elbow=list(transform @ upper_rest.tail_local),
                rest_wrist=list(transform @ lower_rest.tail_local),
                front=spec.get("front", "-Y"),
                near_camera_depth=float(spec.get("near_camera_depth_m", -0.18)),
                arm_depth_offset=float(spec.get("arm_depth_offset_m", 0.0)),
                confidence_threshold=float(spec.get("confidence_threshold", 0.5)))
            fits[side] = image_fit
            _aim_arm_chain(rig, side, solved_by_side[side])
    solutions = {}
    for side, spec in arm_specs.items():
        solved, image_fit = solved_by_side[side], fits[side]
        lower = rig.pose.bones["lowerarm_" + side]
        roll = float(spec.get("forearm_roll_radians", 0.0))
        if not math.isfinite(roll):
            raise ValueError("forearm_roll_radians must be finite")
        if roll:
            matrix = lower.matrix.copy()
            matrix = matrix @ Matrix.Rotation(roll, 4, "Y")
            lower.matrix = matrix
            bpy.context.view_layer.update()
        finger_curl = float(spec.get("finger_curl_radians", 0.0))
        thumb_curl = float(spec.get("thumb_curl_radians", finger_curl))
        if not math.isfinite(finger_curl + thumb_curl):
            raise ValueError("finger curl angles must be finite")
        for digit in ("index", "middle", "ring", "pinky"):
            for joint, factor in (("01", 1.0), ("02", 0.85), ("03", 0.65)):
                name = "%s_%s_%s" % (digit, joint, side)
                finger = rig.pose.bones.get(name)
                if finger is not None:
                    finger.rotation_mode = "XYZ"
                    finger.rotation_euler.x += finger_curl * factor
        for joint, factor in (("01", 1.0), ("02", 0.8), ("03", 0.55)):
            finger = rig.pose.bones.get("thumb_%s_%s" % (joint, side))
            if finger is not None:
                finger.rotation_mode = "XYZ"
                finger.rotation_euler.x += thumb_curl * factor
        bpy.context.view_layer.update()
        solutions[side] = {**solved, "forearm_roll_radians": roll,
                           "finger_curl_radians": finger_curl,
                           "thumb_curl_radians": thumb_curl,
                           "image_plane_fit": image_fit,
                           "segment_lengths_m": {"upperarm": float((Vector(solved["elbow"]) -
                                                                       Vector(solved["shoulder"])).length),
                                                 "forearm": float((Vector(solved["wrist"]) -
                                                                      Vector(solved["elbow"])).length)}}
    # Palm contacts run after every chain is aimed: a crossed hand targets the
    # opposite arm's posed surface, not its rest position.
    for side, spec in arm_specs.items():
        if "palm_contact" in spec:
            solutions[side]["palm_contact"] = align_palm_to_bone(rig, side, spec["palm_contact"])
    return solutions


def image_landmark_observations(rig, transform, spec, shoulder, lengths, use_contacts=True):
    """Turn torso-normalised image landmarks into exact 3D joint observations.

    ``image_landmarks`` holds ``elbow``/``wrist`` records with ``uv`` (see
    ``torso_plane_point``) and ``confidence``; optional ``depth_m`` priors and
    ``depth_weight`` resolve single-view depth. Lengths stay rigid.
    ``contacts`` entries name a posed ``target_bone`` (rig space) with
    ``standoff_m``, ``extension_m`` and ``weight`` for capsule hand placement.
    """
    marks = spec["image_landmarks"]
    bones = rig.data.bones
    shoulders = [list(transform @ bones["upperarm_" + s].head_local) for s in ("l", "r")]
    hips = [list(transform @ bones["thigh_" + s].head_local) for s in ("l", "r")]
    depth = marks.get("depth_m", {})
    fit = fit_arm_to_image_plane(
        shoulder, float(lengths["shoulder_elbow"]), float(lengths["elbow_wrist"]),
        torso_plane_point(marks["elbow"]["uv"], shoulders, hips),
        torso_plane_point(marks["wrist"]["uv"], shoulders, hips),
        elbow_confidence=float(marks["elbow"].get("confidence", 1.0)),
        wrist_confidence=float(marks["wrist"].get("confidence", 1.0)),
        elbow_depth=depth.get("elbow"), wrist_depth=depth.get("wrist"),
        depth_weight=float(marks.get("depth_weight", 0.05)), front=spec.get("front", "-Y"),
        contacts=[{**dict(zip(("head", "tail"), bone_subsegment(rig, c["target_bone"],
                                                               c.get("segment_range", (0.0, 1.0)),
                                                               c.get("offset_m", (0.0, 0.0, 0.0))))),
                   "standoff": float(c.get("standoff_m", 0.065)),
                   "extension": float(c.get("extension_m", 0.0)),
                   "weight": float(c.get("weight", 1.0))}
                  for c in (marks.get("contacts", []) if use_contacts else [])])
    fit["contact_targets"] = [c["target_bone"] for c in marks.get("contacts", [])] if use_contacts else []
    observations = {name: {"point": fit[name], "confidence": 1.0} for name in ("elbow", "wrist")}
    return observations, fit


def bone_subsegment(rig, bone_name, segment_range=(0.0, 1.0), offset=(0.0, 0.0, 0.0)):
    """Posed rig-space head/tail of a bone restricted to a [start, end] fraction range.

    ``offset`` (rig-space metres) translates the segment, e.g. onto the front
    surface of a limb so a contact approaches from the camera side.
    """
    start, end = map(float, segment_range)
    if not (0.0 <= start < end <= 1.0):
        raise ValueError("segment_range must satisfy 0 <= start < end <= 1")
    shift = Vector(offset)
    bone = rig.pose.bones[bone_name]
    axis = bone.tail - bone.head
    return list(bone.head + axis * start + shift), list(bone.head + axis * end + shift)


def align_palm_to_bone(rig, side, spec):
    """Lay a palm on a target limb modelled as a capsule around its bone axis.

    Each pass twists the forearm about its own axis (bounded) so the palm
    normal (``palm_normal_local`` in the hand frame) faces the target axis,
    then bends the wrist (bounded swing about the wrist) until the palm
    centre, midway from wrist to middle knuckle, sits ``standoff_m`` from the
    axis (limb radius plus palm half thickness). Wrist positions never move.
    """
    lower = rig.pose.bones["lowerarm_" + side]
    hand = rig.pose.bones["hand_" + side]
    segment_range = spec.get("segment_range", (0.0, 1.0))
    offset = spec.get("offset_m", (0.0, 0.0, 0.0))
    knuckle = rig.pose.bones.get("middle_01_" + side)
    local_normal = Vector(spec.get("palm_normal_local", (0.0, 0.0, 1.0))).normalized()
    standoff = float(spec.get("standoff_m", 0.06))
    twist_limits = tuple(spec.get("twist_limits_radians", (-1.0, 1.0)))
    swing_limit = float(spec.get("swing_limit_radians", 0.8))
    passes, total_twist = [], 0.0
    for _ in range(int(spec.get("passes", 2))):
        centre = (hand.head + (knuckle.head if knuckle else hand.tail)) * 0.5
        head, tail = map(Vector, bone_subsegment(rig, spec["target_bone"], segment_range))
        axis = tail - head
        fraction = min(1.0, max(0.0, (centre - head).dot(axis) / max(axis.length_squared, 1e-12)))
        closest = head + axis * fraction
        normal = hand.matrix.to_3x3() @ local_normal
        twist_axis = (lower.tail - lower.head).normalized()
        remaining = (twist_limits[0] - total_twist, twist_limits[1] - total_twist)
        turn = twist_swing_alignment(list(normal), list(closest - centre), list(twist_axis),
                                     twist_limits=remaining, swing_limit=0.0)
        if turn["twist"]:
            lower.matrix = lower.matrix @ Matrix.Rotation(turn["twist"], 4, "Y")
            bpy.context.view_layer.update()
            total_twist += turn["twist"]
        centre = (hand.head + (knuckle.head if knuckle else hand.tail)) * 0.5
        head, tail = bone_subsegment(rig, spec["target_bone"], segment_range, offset)
        landing = swing_point_to_segment_surface(list(hand.head), list(centre), head, tail,
                                                 standoff, swing_limit)
        if landing["angle"] > 0:
            matrix = hand.matrix.copy()
            swung = Matrix.Rotation(landing["angle"], 4, Vector(landing["axis"])) @ matrix
            swung.translation = matrix.translation
            hand.matrix = swung
            bpy.context.view_layer.update()
        passes.append({"twist": turn["twist"], "palm_residual_rad_before_swing": turn["residual_rad"],
                       "swing": landing["angle"], "swing_axis": landing["axis"],
                       "palm_centre_axis_distance_m": landing["surface_distance_m"],
                       "surface_error_m": landing["surface_error_m"]})
    return {"target_bone": spec["target_bone"], "palm_normal_local": list(local_normal),
            "standoff_m": standoff, "total_forearm_twist_radians": total_twist, "passes": passes}


def fit_commander_reference_pose(rig, lengths, observation_path):
    """Aim the MPFB arm chains from observed 3D pose vectors; retain confidence priors."""
    if not os.path.isfile(observation_path):
        return {"status": "no observation file", "path": observation_path}
    with open(observation_path, encoding="utf8") as stream:
        observation = json.load(stream)
    landmarks = observation["landmarks"]

    def point(name):
        record = landmarks[name]
        world = record.get("mediapipe_world_estimate_m")
        if world is None:
            raise ValueError("landmark observation lacks 3D estimate: " + name)
        return (Vector((world[0], -world[2], world[1])),
                float(record["visibility"]) * float(record["presence"]),
                Vector(record["pixel_xy"]))

    def aim(bone_name, target_vector):
        bone = rig.pose.bones[bone_name]
        bone.rotation_mode = "XYZ"
        current = bone.tail - bone.head
        if current.length < 1e-8 or target_vector.length < 1e-8:
            raise ValueError("cannot aim degenerate bone " + bone_name)
        delta = current.normalized().rotation_difference(target_vector.normalized())
        matrix = bone.matrix.copy()
        matrix3 = delta.to_matrix().to_4x4() @ matrix
        matrix3.translation = matrix.translation
        bone.matrix = matrix3

    results = {}
    for side, suffix in (("l", "_l"), ("r", "_r")):
        shoulder, sc, shoulder_px = point("shoulder" + suffix)
        elbow, ec, elbow_px = point("elbow" + suffix)
        wrist, wc, wrist_px = point("wrist" + suffix)
        elbow_vector, wrist_vector = elbow - shoulder, wrist - shoulder
        upper = rig.data.bones["upperarm" + suffix]
        lower = rig.data.bones["lowerarm" + suffix]
        prior_elbow = upper.tail_local - upper.head_local
        prior_wrist = prior_elbow + lower.tail_local - lower.head_local
        projected_upper = float((elbow_px - shoulder_px).length)
        pixels_per_metre = projected_upper / float(lengths["shoulder_elbow"])
        if pixels_per_metre <= 1e-6:
            raise ValueError("cannot infer image-plane scale from visible shoulder-elbow landmarks")
        prior_method = "rest-pose 3D"
        if wc < 0.5:
            prior_wrist = Vector(((wrist_px.x - shoulder_px.x) / pixels_per_metre,
                                  prior_wrist.y,
                                  -(wrist_px.y - shoulder_px.y) / pixels_per_metre))
            prior_method = "observed 2D wrist with MPFB rest-pose depth prior"
        fit = template_fit_pose([0, 0, 0], list(elbow_vector), list(wrist_vector), sc, ec, wc,
                                lengths["shoulder_elbow"], lengths["elbow_wrist"],
                                prior_elbow=list(prior_elbow), prior_wrist=list(prior_wrist),
                                prior_shoulder=[0, 0, 0], pole=[0, 0, 1])
        fit["prior_method"] = prior_method
        fit["source_image_landmarks_px"] = {"shoulder": list(shoulder_px), "elbow": list(elbow_px),
                                             "wrist": list(wrist_px)}
        projected = {name: [float(shoulder_px.x + pixels_per_metre * vector[0]),
                             float(shoulder_px.y - pixels_per_metre * vector[2])]
                     for name, vector in (("shoulder", (0.0, 0.0, 0.0)),
                                          ("elbow", fit["elbow"]), ("wrist", fit["wrist"]))}
        fit["projection_diagnostic"] = {
            "model": "orthographic image plane aligned to Blender X/Z; per-arm scale from detected shoulder-elbow span",
            "pixels_per_metre": pixels_per_metre,
            "projected_landmarks_px": projected,
            "residuals_px": {name: float((Vector(projected[name]) - image_point).length)
                             for name, image_point in (("elbow", elbow_px), ("wrist", wrist_px))}}
        elbow_target = Vector(fit["elbow"])
        wrist_target = Vector(fit["wrist"])
        aim("upperarm" + suffix, elbow_target)
        aim("lowerarm" + suffix, wrist_target - elbow_target)
        results[side] = fit
    return {"status": "fitted from detector 3D pose estimate", "coordinate_mapping": "stored MP x,up,depth -> Blender x,-depth,up",
            "camera_assumption": observation.get("camera"), "arms": results,
            "uncertainty": "MediaPipe world estimates are uncalibrated; hidden landmarks use MPFB rest-pose priors"}


def build(config_path, out_dir):
    with open(config_path, encoding="utf8") as stream:
        config = json.load(stream)
    view_specs = config.get("views", [])
    views = [ProjectedSegmentView(v["pose_id"], v["landmarks"], v["scale_px_per_m"],
                                  held_out=v.get("held_out", False),
                                  identity=v.get("identity", "commander"),
                                  projected_fraction=v.get("projected_fraction"))
             for v in view_specs]
    fit = fit_projected_proportions(views, config["template_priors_m"],
                                    config.get("relative_anatomy_bounds", 0.15),
                                    config.get("training_identity", "commander")) if views else None
    held_out = fit.held_out if fit else []
    os.makedirs(out_dir, exist_ok=True)
    reset_scene()
    desc = template.Description(config.get("body", {"height_cm": 175, "sex": "neutral"}))
    body, macro_height = template.create_human_with_height(desc)
    rig = template.HumanService.add_builtin_rig(body, "game_engine")
    rig.name = "Human.rig"
    body.name = "Human.body"
    body.data.name = "Human.body.mesh"
    body["coordinate_convention"] = "Blender world metres; +Z up, +X character left, -Y forward"
    body["target_height_m"] = float(desc.height_cm) / 100.0
    body["macro_height_control"] = float(macro_height)
    segment_lengths = (fit.lengths if fit else
                       {name: float(value) for name, value in config.get("template_priors_m", {}).items()})
    rest_fit = apply_rest_proportions(body, rig, segment_lengths) if segment_lengths else {}
    body["shape_fit_state"] = "confidence-weighted segment deformation applied to skin and rest bones"
    body["applied_segment_rest_lengths_m"] = json.dumps({name: row["length_m"]
                                                         for name, row in rest_fit.get("segments", {}).items()})
    rig["pose_control_schema"] = "named pose bone -> XYZ local Euler radians; frame 1 is neutral; controls animate weighted skin"
    axis_calibration = calibrate_joint_axes(rig)
    rig["joint_axis_calibration"] = json.dumps(axis_calibration)
    head = rig.pose.bones.get("head")
    if head is None or rig.pose.bones.get("neck_01") is None:
        raise RuntimeError("MPFB game_engine rig is missing head or neck_01")
    head_bone, neck_bone = rig.data.bones["head"], rig.data.bones["neck_01"]
    head_start, head_end = rig.matrix_world @ head_bone.head_local, rig.matrix_world @ head_bone.tail_local
    neck_start, neck_end = rig.matrix_world @ neck_bone.head_local, rig.matrix_world @ neck_bone.tail_local
    head_axis = head_end - head_start
    anchor_positions = {
        "eye_l": Vector((head_start.x - .032, head_start.y - .06, head_start.z + .62 * head_axis.length)),
        "eye_r": Vector((head_start.x + .032, head_start.y - .06, head_start.z + .62 * head_axis.length)),
        "chin": Vector((head_start.x, head_start.y - .055, head_start.z + .18 * head_axis.length)),
        "neck": (neck_start + neck_end) * .5,
    }
    for anchor_name, position in anchor_positions.items():
        anchor = bpy.data.objects.new("FaceAnchor." + anchor_name, None)
        bpy.context.scene.collection.objects.link(anchor)
        anchor.empty_display_type = "SPHERE"
        anchor.empty_display_size = .012
        anchor.parent = rig
        anchor.parent_type = "BONE"
        anchor.parent_bone = "head" if anchor_name != "neck" else "neck_01"
        anchor.matrix_world = Matrix.Translation(position)
        anchor.hide_render = True
        anchor["anchor_role"] = "approximate world-space head registration; replace with fitted ICT landmarks"
    material_clay(body)
    reference_controls = config.get("reference_controls", {})
    validate_pose_controls(reference_controls, set(rig.pose.bones.keys()))
    apply_pose(rig, reference_controls)
    arm_solutions = apply_reference_arms(body, rig, config.get("reference_arms", {}),
                                         segment_lengths or {"shoulder_elbow": .31, "elbow_wrist": .255})
    for bone in rig.pose.bones:
        bone.keyframe_insert(data_path="rotation_euler", frame=2, group=bone.name)
        bone.rotation_euler = (0.0, 0.0, 0.0)
    reference_pose = {"status": "body-local IK landmarks" if arm_solutions else "explicit named reference controls",
                      "controls": reference_controls, "arms": arm_solutions}
    for frame, spec in enumerate(config.get("poses", []), start=3):
        controls = spec.get("controls", {})
        validate_pose_controls(controls, set(rig.pose.bones.keys()))
        apply_pose(rig, controls)
        for bone in rig.pose.bones:
            bone.keyframe_insert(data_path="rotation_euler", frame=frame, group=bone.name)
        spec["frame"] = frame
        for bone in rig.pose.bones:
            bone.rotation_euler = (0.0, 0.0, 0.0)
    for bone in rig.pose.bones:
        bone.rotation_mode = "XYZ"
        bone.rotation_euler = (0.0, 0.0, 0.0)
        bone.keyframe_insert(data_path="rotation_euler", frame=1, group=bone.name)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, max(2, len(config.get("poses", [])) + 2)
    scene.frame_set(1)
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x, scene.render.resolution_y = 800, 1000
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    if scene.world is None:
        scene.world = bpy.data.worlds.new("Human Study World")
    scene.world.color = (.055, .055, .055)
    setup_camera(scene, float(desc.height_cm) / 100.0)
    add_lights(scene, float(desc.height_cm) / 100.0)
    scene.render.filepath = os.path.join(out_dir, "neutral.png")
    bpy.ops.render.render(write_still=True)
    render(scene, os.path.join(out_dir, "reference-fit.png"), 2)
    for view in config.get("render_views", []):
        setup_camera(scene, float(desc.height_cm) / 100.0,
                     center_z=view.get("center_z"), ortho_scale=view.get("ortho_scale"),
                     yaw=float(view.get("yaw_radians", 0.0)))
        render(scene, os.path.join(out_dir, view["image"]), 2)
    for frame, spec in enumerate(config.get("poses", []), start=3):
        scene.frame_set(1)
        apply_pose(rig, spec.get("controls", {}))
        image_name = spec.get("image", "pose-%02d.png" % (frame - 2))
        render(scene, os.path.join(out_dir, image_name), frame)
        for bone in rig.pose.bones:
            bone.rotation_euler = (0, 0, 0)
    scene.frame_set(1)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, "Body.blend"), compress=True)
    scene.frame_set(2)
    bpy.context.view_layer.update()
    evaluated_arm_fk = {}
    for side, target in arm_solutions.items():
        to_body = body.matrix_world.inverted() @ rig.matrix_world
        upper = rig.pose.bones["upperarm_" + side]
        lower = rig.pose.bones["lowerarm_" + side]
        measured = {"shoulder": list(to_body @ upper.head),
                    "elbow": list(to_body @ upper.tail),
                    "wrist": list(to_body @ lower.tail)}
        errors = {name: float(np.linalg.norm(np.asarray(measured[name]) - np.asarray(target[name])))
                  for name in ("shoulder", "elbow", "wrist")}
        lengths = {"upperarm": float(np.linalg.norm(np.asarray(measured["elbow"]) -
                                                     np.asarray(measured["shoulder"]))),
                   "forearm": float(np.linalg.norm(np.asarray(measured["wrist"]) -
                                                    np.asarray(measured["elbow"])))}
        if max(errors.values(), default=0.0) > 1e-3:
            raise RuntimeError("evaluated arm FK differs from requested pose: " + side)
        evaluated_arm_fk[side] = {"joint_positions_body_local_m": measured,
                                  "joint_target_errors_m": errors,
                                  "measured_segment_lengths_m": lengths}
    scene.frame_set(1)
    fit_report = {
        "version": 1,
        "body_source": "locally installed MPFB base mesh and game_engine rig; no asset copied",
        "body_configuration": {"sex": desc.sex, "female": desc.female, "height_cm": desc.height_cm,
                               "requested_macros": {name: float(value) for name, value in
                                                    template.phenotype(desc, macro_height).items()
                                                    if name in ("gender", "muscle", "weight", "proportions", "height")}},
        "reference_images": config.get("references", []),
        "fit": {"shared_lengths_m": fit.lengths, "measurements": fit.measurements,
                "held_out_pose_scores": held_out,
                "observation_model": "projected lengths are lower bounds unless 3D pose fraction is known",
                "training_identity": config.get("training_identity", "commander"),
                "relative_anatomy_bounds": config.get("relative_anatomy_bounds", 0.15)}
        if fit else {"shared_lengths_m": {}, "measurements": {}, "held_out_pose_scores": []},
        "shape_application": {"method": "smooth vertex-group-weighted axial rest deformation with connected rest-bone updates",
                               **rest_fit},
        "reference_pose": reference_pose,
        "evaluated_reference_fk": evaluated_arm_fk,
        "joint_axis_calibration": axis_calibration,
        "pose_controls": config.get("poses", []),
        "uncertainty": config.get("uncertainty", {}),
        "limitations": ["MediaPipe world points are uncalibrated scale/depth estimates",
                        "hidden landmarks use explicit rest-pose priors and are flagged",
                        "image-plane residuals need a calibrated camera for absolute pixel claims"]}
    with open(os.path.join(out_dir, "fit.json"), "w", encoding="utf8") as stream:
        json.dump(fit_report, stream, indent=2)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(args) != 2:
        raise SystemExit("usage: build.py -- config.json output-dir")
    build(os.path.abspath(args[0]), os.path.abspath(args[1]))
