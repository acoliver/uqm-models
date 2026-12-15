from pathlib import Path
import os
import sys

import bpy

D = Path(__file__).resolve()
source_root = Path(os.environ.get("UQM_SOURCE_ROOT", D.parents[3] / "characters" / "commander" / "source"))
sys.path[:0] = [str(source_root / name) for name in ("waist_tailor_01", "grip_refine_01")]
from waist import apply_waist
from hand import apply_hand

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(args) != 1:
    raise SystemExit("Usage: Blender ... --python build.py -- <new-output.blend>")
out = Path(args[0]).resolve()
if out.exists():
    raise SystemExit(f"Refusing to overwrite existing blend: {out}")
out.parent.mkdir(parents=True, exist_ok=True)

scene = bpy.context.scene
assert (scene.frame_start, scene.frame_end, scene.render.fps, scene.render.fps_base) == (1, 182, 24, 1)
scene.frame_set(1)
print("SOURCE RENDER", scene.render.engine, scene.render.image_settings.file_format, scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage, scene.eevee.taa_render_samples, scene.render.use_sequencer, scene.render.filepath, flush=True)
print("WAIST", [obj.name for obj in apply_waist(scene)], flush=True)
bpy.context.view_layer.update()
print("HAND", apply_hand(scene).node_group.name, flush=True)
bpy.context.view_layer.update()
scene.render.threads_mode = "FIXED"
scene.render.threads = 2
scene.render.filepath = str(out.parent / "frames" / "f")
bpy.ops.wm.save_as_mainfile(filepath=str(out), relative_remap=True)
scene.render.filepath = str(out.parent / "combined_f001.png")
bpy.ops.render.render(write_still=True)
