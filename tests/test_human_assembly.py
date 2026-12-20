import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from human_assembly.cli import build_parser, resolve_paths
from human_assembly.config import read_config


def test_cli_requires_both_source_blends_and_output_directory():
    parser = build_parser()
    args = parser.parse_args(["--body", "body.blend", "--face", "face.blend", "--output-dir", "assembled"])
    paths = resolve_paths(args)
    assert paths.body.name == "body.blend"
    assert paths.face.name == "face.blend"
    assert paths.output_dir.name == "assembled"
    assert paths.anchors is None
    assert paths.reference is None


def test_cli_accepts_optional_anchor_override_and_blender_path():
    args = build_parser().parse_args([
        "--body", "body.blend", "--face", "face.blend", "--output-dir", "assembled",
        "--anchors", "anchors.json", "--blender", "/opt/blender",
    ])
    paths = resolve_paths(args)
    assert paths.anchors.name == "anchors.json"
    assert paths.blender == Path("/opt/blender").resolve()


def test_default_neck_trim_preserves_the_full_donor_jaw_and_cuts_below_body_face():
    assert read_config(None)["trim_z_offset"] == 0.0


def test_anchor_override_can_adjust_neck_trim_offset(tmp_path):
    override = tmp_path / "anchors.json"
    override.write_text(json.dumps({"trim_z_offset": -0.09}), encoding="utf-8")
    assert read_config(override)["trim_z_offset"] == -0.09
