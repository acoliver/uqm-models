"""Portability tests for tools/joint_lab/verify_reopen.py.

The script runs inside Blender, but its output-path resolution must not
depend on a particular account or checkout. These tests exercise the
pure helpers with plain Python and never launch Blender.
"""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "tools"
    / "joint_lab"
    / "verify_reopen.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("verify_reopen", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def reopen():
    return _load_module()


def test_default_output_sits_beside_the_opened_blend_file(reopen, tmp_path):
    blend = tmp_path / "someone-else" / "checkout" / "validated" / "t06_reopen_baseline.blend"
    blend.parent.mkdir(parents=True)
    blend.touch()

    assert reopen.default_output_path(str(blend)) == blend.parent / "reopen_check.json"


def test_default_output_uses_script_relative_root_for_unsaved_blend(reopen):
    expected = (
        Path(reopen.__file__).resolve().parents[2]
        / "scratch"
        / "human-lab"
        / "joints"
        / "validated"
        / "reopen_check.json"
    )
    # The fallback is derived from the script location, not a literal
    # account or checkout path, so it follows any checkout.
    assert reopen.default_output_path("") == expected
    assert reopen.default_output_path("").parent == Path(reopen.__file__).resolve().parents[2] / "scratch" / "human-lab" / "joints" / "validated"


def test_explicit_positional_argument_overrides_default(reopen, tmp_path):
    explicit = tmp_path / "custom" / "reopen_check.json"
    blend = tmp_path / "validated" / "t06_reopen_baseline.blend"

    assert reopen.resolve_output_path(["blender", "--", str(explicit)], str(blend)) == explicit.resolve()


def test_explicit_output_flag_overrides_default(reopen, tmp_path):
    explicit = tmp_path / "flagged.json"
    blend = tmp_path / "validated" / "t06_reopen_baseline.blend"

    assert reopen.resolve_output_path(["blender", "--", "--output", str(explicit)], str(blend)) == explicit.resolve()
    assert reopen.resolve_output_path(["blender", "--", f"--output={explicit}"], str(blend)) == explicit.resolve()


def test_no_argument_after_dashdash_uses_default(reopen, tmp_path):
    blend = tmp_path / "validated" / "t06_reopen_baseline.blend"

    assert reopen.resolve_output_path(["blender", "--"], str(blend)) == blend.parent / "reopen_check.json"
    assert reopen.resolve_output_path(["blender"], str(blend)) == blend.parent / "reopen_check.json"


def test_output_flag_without_value_is_rejected(reopen):
    with pytest.raises(SystemExit):
        reopen.parse_output_argument(["blender", "--", "--output"])


def test_write_record_creates_parent_directories_and_writes_json(reopen, tmp_path):
    path = tmp_path / "nested" / "validated" / "reopen_check.json"
    record = {"evaluated_vertices": 3, "body": "Example"}

    reopen.write_record(path, record)

    assert json.loads(path.read_text()) == record


def test_script_contains_no_hardcoded_account_or_checkout_path():
    text = SCRIPT.read_text()
    assert "/home/" not in text
    assert "acoliver" not in text
    assert "branch-1" not in text
