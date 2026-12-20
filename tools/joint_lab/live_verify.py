"""Fresh-process bone-only verification of the saved corrective driver."""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.joint_lab.live_elbow import _world_vertices, _pose

out = Path(bpy.data.filepath).parent
rig = bpy.data.objects["Commander.NativeRig"]
objs = {key: bpy.data.objects[f"LIVE A/B | {key}"] for key in ("disabled", "t06_existing", "live")}
key_data = objs["live"].data.shape_keys
corrective = key_data.key_blocks["LIVE elbow volume | pose tapered"]
path = f'key_blocks["{corrective.name}"].value'
driver = next(fc.driver for fc in key_data.animation_data.drivers if fc.data_path == path)
variable_types = [variable.type for variable in driver.variables]
if variable_types != ["TRANSFORMS", "TRANSFORMS", "TRANSFORMS"]:
    raise RuntimeError(f"corrective is not driven only by native transform variables: {variable_types}")

rows = []
motions = (
    ("held", (0.0, 0.0, 0.0)),
    ("fold_target", (75.0, 125.0, 20.0)),
    ("perturbed_intermediate", (42.0, 93.0, 13.0)),
    ("release", (10.0, 20.0, 0.0)),
)
for name, angles in motions:
    _pose(rig, *angles)
    bpy.context.view_layer.update()
    value = float(corrective.value)
    surfaces = {key: _world_vertices(obj) for key, obj in objs.items()}
    rows.append({
        "motion": name,
        "bone_angles_degrees_set_after_reopen": list(angles),
        "driver_value": value,
        "driver_valid": driver.is_valid,
        "live_vs_t06_max_m": float(np.linalg.norm(surfaces["live"] - surfaces["t06_existing"], axis=1).max()),
        "live_vs_t06_rms_m": float(np.sqrt(np.mean(np.sum((surfaces["live"] - surfaces["t06_existing"]) ** 2, axis=1)))),
        "disabled_vs_t06_max_m": float(np.linalg.norm(surfaces["disabled"] - surfaces["t06_existing"], axis=1).max()),
    })
values = {row["motion"]: row["driver_value"] for row in rows}
if not driver.is_valid or not np.isclose(values["held"], 0.0, atol=1e-8) or not np.isclose(values["release"], 0.0, atol=1e-8):
    raise RuntimeError(f"held/release corrective did not return to zero: {values}")
if not np.isclose(values["fold_target"], 1.0, atol=1e-5) or not 0.0 < values["perturbed_intermediate"] < 1.0:
    raise RuntimeError(f"native rotation driver failed target/intermediate activation: {values}")
if rows[1]["live_vs_t06_max_m"] <= 0.0 or rows[2]["live_vs_t06_max_m"] <= 0.0:
    raise RuntimeError("active corrective did not change the evaluated render-visible surface")
record = {
    "blend": bpy.data.filepath,
    "corrective_shape_key": corrective.name,
    "driver_expression": driver.expression,
    "driver_variable_types": variable_types,
    "custom_property_controls_used": False,
    "poses_set_by_writing_only_pose_bone_rotations": True,
    "rows": rows,
}
(out / "reopen_verification.json").write_text(json.dumps(record, indent=2) + "\n")
print("LIVE_REOPEN_VERIFY", json.dumps(record))
