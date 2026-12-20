"""The comparison sheet composes the audit renders, reference crops and the audit verdict."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from PIL import Image  # noqa: E402

from human_transfer.sheet import PANELS, compose_sheet  # noqa: E402


def test_compose_sheet_writes_every_panel_and_marks_missing_ones(tmp_path):
    renders = tmp_path / "renders"
    renders.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    for i, (name, _label) in enumerate(PANELS):
        if i == 3:
            continue  # one missing render is drawn as an explicit gap
        Image.new("RGB", (64, 64), (100 + i, 100, 100)).save(renders / f"{name}.png")
    for name in ("original_head_front", "original_head_side"):
        Image.new("RGB", (64, 64), (50, 50, 50)).save(work / f"{name}.png")
    ref = tmp_path / "concept.png"
    Image.new("RGB", (800, 600), (200, 50, 50)).save(ref)
    out = tmp_path / "sheet.png"
    audit = {"passed": False, "checks": [{"name": "a check", "passed": True}, {"name": "b check", "passed": False}]}
    missing = compose_sheet(renders, work, ref, [(0, 0, 400, 600), (100, 0, 300, 200)], out, audit)
    assert out.exists()
    im = Image.open(out)
    assert im.width >= 1200 and im.height >= 600
    assert missing == [PANELS[3][0]]


def test_compose_sheet_works_without_a_reference(tmp_path):
    (tmp_path / "r").mkdir()
    (tmp_path / "w").mkdir()
    out = tmp_path / "s.png"
    compose_sheet(tmp_path / "r", tmp_path / "w", None, [], out, {"passed": True, "checks": []})
    assert out.exists()
