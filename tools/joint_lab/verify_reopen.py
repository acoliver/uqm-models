"""Verify the saved baseline copy in a fresh Blender process.

Run with Blender as ``blender -b <file>.blend --python
<this script> -- [output.json]``. The optional output argument may also
be given as ``--output PATH``. Without an explicit output path the
report is written next to the opened ``.blend`` file, falling back to
``scratch/human-lab/joints/validated/reopen_check.json`` relative to
this checkout when the file has not been saved yet.
"""

import hashlib
import json
import sys
from pathlib import Path

try:
    import bpy
except ModuleNotFoundError:  # Allow unit tests to import the path helpers.
    bpy = None

import numpy as np

DEFAULT_FILENAME = "reopen_check.json"
DEFAULT_DIRECTORY = Path("scratch") / "human-lab" / "joints" / "validated"


def default_output_path(source_path):
    """Return the default report path for an opened blend file."""
    if source_path:
        return Path(source_path).parent / DEFAULT_FILENAME
    return Path(__file__).resolve().parents[2] / DEFAULT_DIRECTORY / DEFAULT_FILENAME


def parse_output_argument(argv):
    """Return the explicit output path after ``--``, or None if omitted."""
    args = list(argv[argv.index("--") + 1:]) if "--" in argv else []
    if not args:
        return None
    if args[0] == "--output":
        if len(args) < 2:
            raise SystemExit("expected: -- --output output.json")
        return Path(args[1])
    if args[0].startswith("--output="):
        value = args[0][len("--output="):]
        if not value:
            raise SystemExit("expected: -- --output=output.json")
        return Path(value)
    if args[0].startswith("--"):
        raise SystemExit(f"unrecognised argument: {args[0]}")
    return Path(args[0])


def resolve_output_path(argv, source_path):
    """Resolve an explicit output argument or the default for source_path."""
    explicit = parse_output_argument(argv)
    if explicit is not None:
        return explicit.resolve()
    return default_output_path(source_path)


def write_record(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")


def main():
    if bpy is None:
        raise SystemExit("verify_reopen.py must run inside Blender")
    body = bpy.data.objects["Commander.NativeBody.NOT_DELIVERABLE"]
    stack = [{"name": m.name, "type": m.type, "show_viewport": bool(m.show_viewport)} for m in body.modifiers]
    for modifier in body.modifiers:
        if modifier.type == "MASK" or modifier.name == "Final skin subdivision":
            modifier.show_viewport = False
    bpy.context.view_layer.update()
    evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        vertices = np.asarray([tuple(vertex.co) for vertex in mesh.vertices], dtype=np.float64)
    finally:
        evaluated.to_mesh_clear()
    source = Path(bpy.data.filepath)
    record = {
        "reopened_file": str(source),
        "blend_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "body": body.name,
        "modifier_stack": stack,
        "centerline_nodes_present_on_primary_body": any(m.type == "NODES" and "centre-line" in m.name.lower() for m in body.modifiers),
        "evaluated_vertices": len(vertices),
        "evaluated_surface_sha256": hashlib.sha256(vertices.tobytes()).hexdigest(),
    }
    path = resolve_output_path(sys.argv, str(source))
    write_record(path, record)
    print("JOINT_LAB_REOPEN_OK", record["evaluated_vertices"], record["evaluated_surface_sha256"])


if __name__ == "__main__":
    main()
