"""Reopen and check a generated body scene's neutral state, rig and pose data."""
import json
import os
import sys

import bpy

path = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.open_mainfile(filepath=path)
scene = bpy.context.scene
rig = bpy.data.objects.get("Human.rig")
body = bpy.data.objects.get("Human.body")
assert rig is not None and body is not None and body.type == "MESH"
assert len(body.data.vertices) > 10000 and len(body.data.polygons) > 10000
assert all(name in rig.pose.bones for name in ("head", "upperarm_l", "lowerarm_l", "thigh_l", "calf_l"))
assert all("FaceAnchor." + name in bpy.data.objects for name in ("eye_l", "eye_r", "chin", "neck"))
assert scene.frame_current == 1
assert all(max(abs(v) for v in bone.rotation_euler) < 1e-6 for bone in rig.pose.bones)
rest_lengths = {bone.name: bone.length for bone in rig.data.bones}
applied_lengths = json.loads(body["applied_segment_rest_lengths_m"])
assert all(abs(rest_lengths[name] - length) < 1e-5 for name, length in applied_lengths.items())
joint_drift = {}
for proximal, distal in (("upperarm_l", "lowerarm_l"), ("upperarm_r", "lowerarm_r"),
                         ("thigh_l", "calf_l"), ("thigh_r", "calf_r")):
    drift = (rig.data.bones[proximal].tail_local - rig.data.bones[distal].head_local).length
    joint_drift[proximal + "." + distal] = drift
    assert drift < 1e-5, proximal + " to " + distal + " rest joint is disconnected"


def evaluated_vertices(frame):
    scene.frame_set(frame)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = body.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        return [tuple(evaluated.matrix_world @ vertex.co) for vertex in mesh.vertices]
    finally:
        evaluated.to_mesh_clear()

neutral = evaluated_vertices(1)
anchors = {name: tuple(bpy.data.objects["FaceAnchor." + name].matrix_world.translation)
           for name in ("eye_l", "eye_r", "chin", "neck")}
scene.frame_set(2)
assert any(max(abs(v) for v in bone.rotation_euler) > 0.1 for bone in rig.pose.bones)
assert all(abs(rig.data.bones[name].length - length) < 1e-9 for name, length in rest_lengths.items())
posed = evaluated_vertices(2)
displacements = [sum((a[i] - b[i]) ** 2 for i in range(3)) ** .5 for a, b in zip(neutral, posed)]
assert max(displacements) > 0.01, "reference IK moved bones but not evaluated skin"
moved_vertices = sum(value > 1e-5 for value in displacements)
control_motion = {}
for frame in range(3, scene.frame_end + 1):
    controlled = evaluated_vertices(frame)
    travel = [sum((a[i] - b[i]) ** 2 for i in range(3)) ** .5 for a, b in zip(neutral, controlled)]
    control_motion[str(frame)] = max(travel)
    assert max(travel) > 0.01, "pose control frame %d moved bones but not evaluated skin" % frame
scene.frame_set(2)
posed_joint_drift = {}
for proximal, distal in (("upperarm_l", "lowerarm_l"), ("upperarm_r", "lowerarm_r")):
    drift = (rig.pose.bones[proximal].tail - rig.pose.bones[distal].head).length
    posed_joint_drift[proximal + "." + distal] = drift
assert max(posed_joint_drift.values()) < 1e-4
scene.frame_set(1)
reopened_neutral = evaluated_vertices(1)
neutral_error = max(sum((a[i] - b[i]) ** 2 for i in range(3)) ** .5
                    for a, b in zip(neutral, reopened_neutral))
assert neutral_error < 1e-7, "neutral surface changed after pose round trip"
assert all(max(abs(v) for v in bone.rotation_euler) < 1e-6 for bone in rig.pose.bones)
anchor_upright = (anchors["eye_l"][2] > anchors["chin"][2] and
                  anchors["eye_r"][2] > anchors["chin"][2] and
                  anchors["chin"][2] > anchors["neck"][2])
assert anchor_upright
assert body.get("shape_fit_state", "").startswith("confidence-weighted segment deformation applied")
audit = {"status": "REOPEN_AUDIT_OK", "vertices": len(body.data.vertices),
         "polygons": len(body.data.polygons), "bones": len(rig.data.bones),
         "frame_contract": {"rest": 1, "reference": 2}, "anchors": anchors,
         "moved_vertices": moved_vertices, "max_skin_motion_m": max(displacements),
         "neutral_roundtrip_error_m": neutral_error, "rest_joint_drift_m": joint_drift,
         "posed_joint_drift_m": posed_joint_drift, "control_skin_motion_m": control_motion,
         "upright_anchors": anchor_upright,
         "segment_lengths_m": rest_lengths, "control_frames": list(control_motion)}
audit_path = os.path.splitext(path)[0] + ".audit.json"
with open(audit_path, "w", encoding="utf8") as stream:
    json.dump(audit, stream, indent=2)
print(json.dumps(audit, indent=2))
print("AUDIT_JSON", audit_path)
