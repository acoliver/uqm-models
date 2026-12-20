"""Fresh-process Blender validation for a saved human face asset."""
import json
import os
import sys

import bpy

args = sys.argv[sys.argv.index("--") + 1:]
blend_path, output_path = map(os.path.abspath, args[:2])
if bpy.data.filepath != blend_path:
    bpy.ops.wm.open_mainfile(filepath=blend_path)
root = bpy.data.objects.get("HumanFaceRoot")
collection = bpy.data.collections.get("HUMAN_FACE")
if root is None or collection is None:
    raise RuntimeError("named face root or collection missing after reopening saved blend")
meshes = [obj for obj in collection.objects if obj.type == "MESH" and obj.data.shape_keys]
if len(meshes) != 1:
    raise RuntimeError(f"expected one shape-key mesh in HUMAN_FACE, got {len(meshes)}")
mesh = meshes[0]
keys = mesh.data.shape_keys.key_blocks
required = ("eyeBlink_L", "eyeBlink_R", "jawOpen", "mouthClose", "mouthSmile_L", "mouthSmile_R",
            "mouthFunnel", "mouthPucker")
missing = [name for name in required if name not in keys]
if missing:
    raise RuntimeError(f"missing expression channels after reopen: {missing}")
if any(key.value != 0.0 for key in keys):
    raise RuntimeError("saved neutral scene has nonzero expression values")
basis = [vertex.co[:] for vertex in keys["Basis"].data]
motion = {}
for name in required:
    if name == "Basis":
        continue
    delta = [((vertex.co[0] - basis[i][0]) ** 2 + (vertex.co[1] - basis[i][1]) ** 2 +
              (vertex.co[2] - basis[i][2]) ** 2) ** 0.5 for i, vertex in enumerate(keys[name].data)]
    motion[name] = {"changed_vertices": sum(value > 1e-7 for value in delta), "max_delta_m": max(delta, default=0.0)}
    if motion[name]["changed_vertices"] == 0:
        raise RuntimeError(f"expression channel {name} has no geometric effect")
if motion["eyeBlink_L"]["changed_vertices"] == motion["eyeBlink_R"]["changed_vertices"] and \
        motion["eyeBlink_L"]["max_delta_m"] == motion["eyeBlink_R"]["max_delta_m"]:
    raise RuntimeError("left and right blink channels appear identical")
images = [image.name for image in bpy.data.images if image.packed_file]
result = {"reopened": bpy.data.filepath, "root": root.name, "collection": collection.name,
          "shape_keys": len(keys) - 1, "required_channels": list(required),
          "neutral_values_zero": True, "packed_images": images, "motion_delta": motion,
          "mesh_vertices": len(mesh.data.vertices), "mesh_polygons": len(mesh.data.polygons)}
with open(output_path, "w") as stream:
    json.dump(result, stream, indent=2)
    stream.write("\n")
