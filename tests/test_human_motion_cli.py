"""CLI contract, output-directory rules, preview GIF and proof sheet for tools/human_motion."""
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from human_motion.cli import (MARKER, OUTPUT_NAMES, build_parser, prepare_output_dir, resolve_paths,  # noqa: E402
                              stage_command, transfer_inputs)
from human_motion.preview import compose_preview  # noqa: E402
from human_motion.sheet import compose_proof_sheet  # noqa: E402


def _transfer(tmp_path):
    t = tmp_path / "transfer"
    (t / "work").mkdir(parents=True)
    for name in ("Human.blend", "work/transfer.npz", "work/body.npz", "work/config.json"):
        (t / name).write_bytes(b"x")
    return t


def test_parser_and_absolute_paths():
    p = build_parser()
    with pytest.raises(SystemExit):
        p.parse_args(["--transfer-dir", "t"])
    a = p.parse_args(["--transfer-dir", "t", "--output-dir", "o", "--blender", "/opt/b", "--keep", "run.log",
                      "--keep", "run.sh"])
    paths = resolve_paths(a)
    assert paths.transfer_dir.is_absolute() and paths.output_dir.is_absolute()
    assert paths.keep == ("run.log", "run.sh") and paths.config is None and paths.evaluator is None


def test_transfer_inputs_lists_every_missing_file(tmp_path):
    t = _transfer(tmp_path)
    found = transfer_inputs(t)
    assert found["blend"] == t / "Human.blend" and found["transfer_npz"].name == "transfer.npz"
    (t / "work" / "body.npz").unlink()
    (t / "Human.blend").unlink()
    with pytest.raises(FileNotFoundError, match="body.npz") as err:
        transfer_inputs(t)
    assert "Human.blend" in str(err.value)


def test_output_dir_new_empty_keep_and_rerun(tmp_path):
    t = _transfer(tmp_path)
    prepare_output_dir(tmp_path / "new", t, keep=())
    assert (tmp_path / "new" / MARKER).exists()
    out = tmp_path / "out"
    out.mkdir()
    (out / "run.log").write_text("log")
    prepare_output_dir(out, t, keep=("run.log",))
    assert (out / "run.log").read_text() == "log"
    for name in ("Human.blend", "preview.gif", "metrics.json"):
        (out / name).write_text("old")
    (out / "renders").mkdir()
    (out / "renders" / "f.png").write_text("old")
    prepare_output_dir(out, t, keep=("run.log",))  # a previous run is cleared, kept files stay
    assert not (out / "Human.blend").exists() and not (out / "renders").exists()
    assert (out / "run.log").exists() and (out / MARKER).exists()
    assert {"Human.blend", "preview.gif", "sheet.png", "metrics.json", "renders", "work"} <= set(OUTPUT_NAMES)


def test_output_dir_refuses_foreign_files_and_input_locations(tmp_path):
    t = _transfer(tmp_path)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "notes.txt").write_text("user file")
    with pytest.raises(ValueError, match="not empty"):
        prepare_output_dir(foreign, t, keep=())
    assert (foreign / "notes.txt").exists()
    marked = tmp_path / "marked"
    marked.mkdir()
    (marked / MARKER).write_text("")
    (marked / "notes.txt").write_text("user file")
    with pytest.raises(ValueError, match="notes.txt"):
        prepare_output_dir(marked, t, keep=())
    with pytest.raises(ValueError, match="transfer"):
        prepare_output_dir(t / "motion", t, keep=())
    with pytest.raises(ValueError, match="transfer"):
        prepare_output_dir(t, t, keep=())


def test_stage_command_runs_blender_in_background_with_two_threads():
    cmd = stage_command(Path("/opt/blender"), "blender_build.py", Path("/in/Human.blend"), ["--x", 1])
    assert cmd[:3] == ["/opt/blender", "-b", "/in/Human.blend"]
    assert cmd[cmd.index("--threads") + 1] == "2" and cmd[cmd.index("--python-exit-code") + 1] == "1"
    assert cmd[cmd.index("-P") + 1].endswith("human_motion/blender_build.py")
    assert cmd[-3:] == ["--", "--x", "1"]


def test_preview_gif_loops_side_by_side_with_labels(tmp_path):
    front, quarter = [], []
    for i in range(6):
        for lst, d in ((front, "f"), (quarter, "q")):
            p = tmp_path / d / f"{i:04d}.png"
            p.parent.mkdir(exist_ok=True)
            Image.new("RGB", (120, 120), (100 + i * 10, 100, 100)).save(p)
            lst.append(p)
    out = tmp_path / "preview.gif"
    info = compose_preview(front, quarter, [f"frame {i}" for i in range(6)], out, fps=24)
    im = Image.open(out)
    assert im.format == "GIF" and im.info.get("loop") == 0 and im.n_frames == 6
    assert im.width == 240 and im.height > 120
    assert info["frames"] == 6 and info["frame_ms"] in (40, 42)
    with pytest.raises(ValueError):
        compose_preview(front, quarter[:3], ["x"] * 6, out, fps=24)


def test_proof_sheet_puts_reference_and_fold_side_by_side_at_equal_height(tmp_path):
    ref = tmp_path / "hero.png"
    Image.new("RGB", (1000, 800), (200, 60, 60)).save(ref)
    fold = tmp_path / "fold.png"
    Image.new("RGB", (480, 600), (150, 150, 150)).save(fold)
    heads = []
    for i in range(4):
        p = tmp_path / f"h{i}.png"
        Image.new("RGB", (300, 300), (120, 120, 120)).save(p)
        heads.append((p, f"head {i}"))
    heads.append((tmp_path / "missing.png", "missing shot"))
    out = tmp_path / "sheet.png"
    info = compose_proof_sheet(ref, (200, 0, 680, 600), (300, 0, 500, 200), fold, heads, ["line a", "line b"],
                               passed=True, out=out)
    assert out.exists() and info["missing"] == ["missing shot"]
    assert info["reference_box"][3] - info["reference_box"][1] == info["fold_box"][3] - info["fold_box"][1]
    assert info["reference_box"][2] <= info["fold_box"][0]  # side by side, reference on the left
    compose_proof_sheet(None, None, None, fold, heads[:1], [], passed=False, out=tmp_path / "s2.png")
