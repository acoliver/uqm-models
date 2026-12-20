"""Command-line and configuration contracts for the optional human transfer tool."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import human_transfer.cli as cli_module  # noqa: E402
import numpy as np  # noqa: E402
from human_transfer.cli import (  # noqa: E402
    blender_command, blender_env, build_parser, resolve_paths, validate_output_dir,
    verify_audit, verify_audit_data)
from human_transfer.config import TransferConfig, load_config  # noqa: E402


def test_parser_requires_body_face_and_output():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--body", "b.blend", "--face", "f.blend"])
    args = parser.parse_args(["--body", "b.blend", "--face", "f.blend", "--output-dir", "out",
                              "--detector", "d.task", "--blender", "/opt/blender"])
    paths = resolve_paths(args)
    assert paths.body.name == "b.blend" and paths.face.name == "f.blend"
    assert paths.output_dir.is_absolute()
    assert paths.config is None and paths.reference is None


def test_output_dir_must_be_new_or_empty(tmp_path):
    body = tmp_path / "in" / "Body.blend"
    face = tmp_path / "in2" / "Face.blend"
    for p in (body, face):
        p.parent.mkdir()
        p.write_bytes(b"x")
    validate_output_dir(tmp_path / "fresh", [body, face])
    (tmp_path / "empty").mkdir()
    validate_output_dir(tmp_path / "empty", [body, face])
    full = tmp_path / "full"
    full.mkdir()
    (full / "a").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        validate_output_dir(full, [body, face])


def test_output_dir_may_not_hold_or_be_an_input_directory(tmp_path):
    body = tmp_path / "in" / "Body.blend"
    body.parent.mkdir()
    body.write_bytes(b"x")
    with pytest.raises(ValueError, match="input"):
        validate_output_dir(tmp_path, [body])
    with pytest.raises(ValueError, match="input"):
        validate_output_dir(body.parent, [body])


def test_blender_command_runs_background_with_two_threads_and_failing_exit_code():
    cmd = blender_command(Path("/opt/blender"), Path("/t/script.py"), Path("/in/Body.blend"), ["--x", "1"])
    assert cmd[0] == "/opt/blender"
    assert "-b" in cmd and cmd[cmd.index("--threads") + 1] == "2"
    assert cmd[cmd.index("--python-exit-code") + 1] == "1"
    assert cmd.index("/in/Body.blend") < cmd.index("-P")
    assert cmd[cmd.index("-P") + 1] == "/t/script.py"
    assert cmd[-3:] == ["--", "--x", "1"]
    no_file = blender_command(Path("/opt/blender"), Path("/t/s.py"), None, [])
    assert "--factory-startup" not in no_file and no_file[-1] == "--"


def test_blender_env_limits_threads_and_sets_user_resources():
    env = blender_env({"PATH": "/bin", "OMP_NUM_THREADS": "16"}, Path("/r/blender_user"))
    assert env["OMP_NUM_THREADS"] == "2" and env["OPENBLAS_NUM_THREADS"] == "2"
    assert env["BLENDER_USER_RESOURCES"] == "/r/blender_user"
    assert env["PATH"] == "/bin"


def test_config_defaults_name_the_expected_scene_contract():
    cfg = TransferConfig()
    assert cfg.body_mesh == "Human.body" and cfg.rig == "Human.rig"
    assert cfg.skin_group == "body" and cfg.fit_groups == ("head",)
    assert cfg.face_mesh == "ICT.head"
    assert cfg.protect_groups == ("ears",)
    assert cfg.eye_helper_groups == ("helper-l-eye", "helper-r-eye")
    assert 0 < cfg.face_depth < 0.1 and 0 < cfg.candidate_min_weight <= 1
    assert cfg.donor_fit_range == (0, 9408)
    assert cfg.warp.sigmas[0] > cfg.warp.sigmas[-1]
    assert 0 < cfg.warp.max_lipschitz < 1


def test_config_json_override_and_validation(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"warp": {"landmark_weight": 3.0, "sigmas": [0.02, 0.01]},
                                "donor_fit_range": [0, 100]}))
    cfg = load_config(path)
    assert cfg.warp.landmark_weight == 3.0 and cfg.warp.sigmas == (0.02, 0.01)
    assert cfg.donor_fit_range == (0, 100)
    assert cfg.transfer.max_distance == TransferConfig().transfer.max_distance
    path.write_text(json.dumps({"bogus": 1}))
    with pytest.raises(ValueError, match="unknown"):
        load_config(path)
    path.write_text(json.dumps({"warp": {"sigmas": [0.01, -0.01]}}))
    with pytest.raises(ValueError, match="sigmas"):
        load_config(path)
    path.write_text(json.dumps({"warp": {"max_lipschitz": 1.0}}))
    with pytest.raises(ValueError, match="injective"):
        load_config(path)
    path.write_text(json.dumps({"transfer": {"min_normal_dot": 2.0}}))
    with pytest.raises(ValueError, match="min_normal_dot"):
        load_config(path)
    assert load_config(None) == TransferConfig()


def test_config_has_rim_weight():
    assert TransferConfig().warp.rim_weight > TransferConfig().warp.landmark_weight


def _valid_audit(passed=True, keys=53, check_count=17):
    checks = [{"name": "expression keys present at zero", "passed": True, "keys": keys, "missing": []}]
    checks += [{"name": f"check {i}", "passed": passed} for i in range(1, check_count)]
    return {"format": "human-transfer-audit-v1", "file": "Human.blend", "passed": passed,
            "checks": checks, "measurements": {}, "renders": []}


def _write_audit(tmp_path, audit):
    path = tmp_path / "audit.json"
    path.write_text(audit if isinstance(audit, str) else json.dumps(audit))
    return path


def test_verify_audit_accepts_passing_audit_with_17_checks_and_53_keys(tmp_path):
    audit = _valid_audit()
    assert verify_audit(_write_audit(tmp_path, audit)) == audit
    assert verify_audit_data(audit, tmp_path / "audit.json") == audit


def test_verify_audit_rejects_failed_audit_naming_failed_checks(tmp_path):
    audit = _valid_audit(passed=False)
    audit["checks"][3]["passed"] = False
    with pytest.raises(RuntimeError, match="did not pass"):
        verify_audit(_write_audit(tmp_path, audit))
    with pytest.raises(RuntimeError, match="check 3"):
        verify_audit_data(audit, tmp_path / "audit.json")


def test_verify_audit_rejects_top_level_passed_without_all_checks_passing(tmp_path):
    audit = _valid_audit()
    audit["checks"][1]["passed"] = False
    with pytest.raises(RuntimeError, match="check 1"):
        verify_audit(_write_audit(tmp_path, audit))


def test_verify_audit_rejects_missing_malformed_and_non_object_audits(tmp_path):
    with pytest.raises(RuntimeError, match="missing"):
        verify_audit(tmp_path / "nope.json")
    with pytest.raises(RuntimeError, match="not valid JSON"):
        verify_audit(_write_audit(tmp_path, "{not json"))
    with pytest.raises(RuntimeError, match="object"):
        verify_audit(_write_audit(tmp_path, "[1, 2]"))


def test_verify_audit_rejects_wrong_format_and_wrong_check_count(tmp_path):
    audit = _valid_audit()
    audit["format"] = "human-transfer-audit-v0"
    with pytest.raises(RuntimeError, match="format"):
        verify_audit(_write_audit(tmp_path, audit))
    with pytest.raises(RuntimeError, match="17"):
        verify_audit(_write_audit(tmp_path, _valid_audit(check_count=16)))
    audit = _valid_audit()
    audit["checks"] = "nope"
    with pytest.raises(RuntimeError, match="17"):
        verify_audit(_write_audit(tmp_path, audit))


def test_verify_audit_rejects_wrong_or_missing_key_count(tmp_path):
    with pytest.raises(RuntimeError, match="53"):
        verify_audit(_write_audit(tmp_path, _valid_audit(keys=52)))
    audit = _valid_audit()
    del audit["checks"][0]["keys"]
    with pytest.raises(RuntimeError, match="53"):
        verify_audit(_write_audit(tmp_path, audit))
    audit = _valid_audit()
    audit["checks"][1] = {"name": "check 1", "passed": True, "keys": 53}
    with pytest.raises(RuntimeError, match="exactly one"):
        verify_audit(_write_audit(tmp_path, audit))


def _run_standalone(monkeypatch, tmp_path, audit):
    body, face = tmp_path / "Body.blend", tmp_path / "Face.blend"
    body.write_bytes(b"body")
    face.write_bytes(b"face")
    detector, blender = tmp_path / "detector.task", tmp_path / "blender"
    detector.touch()
    blender.touch()
    out = tmp_path / "out"

    def fake_run_blender(paths, script, blend, args, log):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"{script} log")
        if script == "blender_audit.py":
            (out / "audit.json").write_text(json.dumps(audit))

    sheet_calls = []

    def fake_sheet(render_dir, work_dir, reference, crops, sheet_out, audit_data):
        sheet_calls.append(audit_data)
        sheet_out.write_bytes(b"sheet")

    def fake_transfer(body_data, face_data, body_px, face_px, cfg):
        return {"arr": np.zeros(1), "report": {"fit": {}, "transfer": {}}}

    monkeypatch.setattr(cli_module, "_run_blender", fake_run_blender)
    monkeypatch.setattr(cli_module, "_load_npz", lambda path: {})
    monkeypatch.setattr("human_transfer.landmarks.detect_landmarks", lambda *a: np.zeros((2, 3)))
    monkeypatch.setattr("human_transfer.fit.run_transfer", fake_transfer)
    monkeypatch.setattr("human_transfer.sheet.compose_sheet", fake_sheet)
    argv = ["--body", str(body), "--face", str(face), "--output-dir", str(out),
            "--detector", str(detector), "--blender", str(blender)]
    return argv, sheet_calls


def test_standalone_cli_fails_on_failed_audit_but_keeps_evidence(tmp_path, monkeypatch):
    argv, sheet_calls = _run_standalone(monkeypatch, tmp_path, _valid_audit(passed=False))
    with pytest.raises(RuntimeError, match="did not pass"):
        cli_module.main(argv)
    out = tmp_path / "out"
    assert sheet_calls, "comparison sheet should still be composed for a failed audit"
    assert (out / "audit.json").is_file() and (out / "comparison.png").is_file()
    assert (out / "work" / "audit.log").is_file()


def test_standalone_cli_succeeds_on_passing_audit(tmp_path, monkeypatch):
    argv, sheet_calls = _run_standalone(monkeypatch, tmp_path, _valid_audit())
    assert cli_module.main(argv) == 0
    assert len(sheet_calls) == 1
