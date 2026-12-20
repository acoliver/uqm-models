import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_character


@pytest.fixture
def resources(tmp_path):
    root = tmp_path / "resources"
    for relative in (
        "blender/blender", "venv/bin/python", "models/ICT-FaceKit/FaceXModel",
        "models/mediapipe/face_landmarker.task", "models/mediapipe/pose_landmarker_heavy.task",
        "calibration/human-body.json",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative.endswith("FaceXModel"):
            path.mkdir(parents=True, exist_ok=True)
            continue
        if relative.endswith("human-body.json"):
            path.write_text(json.dumps({"body_height_cm": 178, "visible_height_fraction": 0.78,
                                       "template_priors_m": {"shoulder_elbow": 0.31, "elbow_wrist": 0.255,
                                                              "hip_knee": 0.446, "knee_ankle": 0.429}}))
            continue
        path.touch()
    for executable in (root / "blender/blender", root / "venv/bin/python"):
        executable.chmod(0o755)
    return root


def make_image(path):
    from PIL import Image

    Image.new("RGB", (100, 100), (128, 128, 128)).save(path)
    return path


def test_cli_accepts_full_image_and_external_resources_without_recipe_or_old_outputs(tmp_path, resources):
    image = make_image(tmp_path / "hero.png")
    output = tmp_path / "build"

    args = build_character.build_parser().parse_args([
        "--image", str(image), "--output-dir", str(output), "--resources", str(resources),
        "--parts-only",
    ])
    job = build_character.load_job(args.image, args.output_dir, args.resources, args.recipe, args.parts_only)

    assert job.input_image == image.resolve()
    assert job.dependencies.blender == resources / "blender/blender"
    assert job.dependencies.body_calibration == (
        build_character.ROOT / "recipes/people/human-body-calibration.json").resolve()
    assert job.parts_only is True
    assert job.output_dir == output.resolve()


def test_full_image_uses_detected_or_fractional_face_crop_and_keeps_crop_provenance(tmp_path):
    image = tmp_path / "hero.png"
    image.touch()
    record = build_character.face_crop_from_fraction(image, (0.2, 0.1, 0.8, 0.7), (1000, 800))

    assert record["crop_xyxy_px"] == [200, 80, 800, 560]
    assert record["source_image"] == str(image.resolve())
    assert record["image_size_px"] == [1000, 800]


def test_commander_profile_crop_matches_verified_full_image_crop():
    profile = json.loads((build_character.ROOT / "recipes/people/commander.json").read_text())
    fraction = profile["face"]["crop_fraction"]
    source_image = build_character.ROOT / "characters/races/commander/hero.png"
    from PIL import Image
    with Image.open(source_image) as image:
        image_size = image.size
    crop = build_character.face_crop_from_fraction(source_image, fraction, image_size)

    assert image_size == (1891, 831)
    assert crop["crop_xyxy_px"] == [420, 0, 660, 280]
    assert profile["face"]["yaw_radians"] == 0.0


def test_checked_in_body_calibration_is_used_when_resources_copy_is_absent(tmp_path):
    image = make_image(tmp_path / "hero.png")
    resource_root = tmp_path / "resources"
    resource_root.mkdir()

    job = build_character.load_job(image, tmp_path / "fresh", resource_root)

    assert job.dependencies.body_calibration == (
        build_character.ROOT / "recipes/people/human-body-calibration.json").resolve()


def test_syreen_profile_crop_targets_face_in_full_landscape_reference():
    profile = json.loads((build_character.ROOT / "recipes/people/syreen.json").read_text())
    source_image = build_character.ROOT / "characters/races/syreen/hero.png"
    from PIL import Image
    with Image.open(source_image) as image:
        image_size = image.size
    crop = build_character.face_crop_from_fraction(source_image, profile["face"]["crop_fraction"], image_size)

    assert image_size == (1891, 831)
    assert crop["crop_xyxy_px"] == [1360, 25, 1675, 410]
    assert profile["face"]["yaw_radians"] == 0.0


def test_body_observation_identity_matches_training_profile_and_fitter_excludes_other_subject():
    from human_body import ProjectedSegmentView, fit_projected_proportions

    observation = build_character.body_observation(
        image_size=(1000, 800),
        landmarks={
            "left_shoulder": (400, 200, 0.95), "left_elbow": (440, 240, 0.9),
            "left_wrist": (460, 280, 0.8), "right_shoulder": (600, 200, 0.95),
            "right_elbow": (640, 230, 0.9), "right_wrist": (540, 380, 0.2),
            "left_hip": (430, 470, 0.9), "right_hip": (570, 470, 0.9),
        },
        calibration={"body_height_cm": 178, "visible_height_fraction": 0.78,
                     "template_priors_m": {"shoulder_elbow": 0.31, "elbow_wrist": 0.255,
                                            "hip_knee": 0.446, "knee_ankle": 0.429}},
        identity="commander",
    )
    assert observation["views"][0]["identity"] == "commander"
    matching = ProjectedSegmentView(
        observation["views"][0]["pose_id"], observation["views"][0]["landmarks"],
        observation["views"][0]["scale_px_per_m"], identity=observation["views"][0]["identity"])
    unrelated = ProjectedSegmentView("other-subject", {"shoulder_elbow": (1.0, 1.0)},
                                     matching.scale_px_per_m, identity="syreen")
    fit = fit_projected_proportions([matching, unrelated], observation["template_priors_m"],
                                    training_identity="commander")

    assert fit.measurements["shoulder_elbow"]["projected_lower_bound_m"] > 0
    assert [item["pose_id"] for item in fit.measurements["shoulder_elbow"]["view_nuisance_fits"]] == [
        "input-image-pose"]


def test_body_observation_uses_detected_image_spans_and_marks_unobserved_as_inferred():
    observation = build_character.body_observation(
        image_size=(1000, 800),
        landmarks={
            "left_shoulder": (400, 200, 0.95), "left_elbow": (440, 240, 0.9),
            "left_wrist": (460, 280, 0.8), "right_shoulder": (600, 200, 0.95),
            "right_elbow": (640, 230, 0.9), "right_wrist": (540, 380, 0.2),
            "left_hip": (430, 470, 0.9), "right_hip": (570, 470, 0.9),
        },
        calibration={"body_height_cm": 178, "visible_height_fraction": 0.78,
                     "template_priors_m": {"shoulder_elbow": 0.31, "elbow_wrist": 0.255,
                                            "hip_knee": 0.446, "knee_ankle": 0.429}},
    )

    assert observation["views"][0]["landmarks"]["shoulder_elbow"][0] > 0
    assert observation["views"][0]["landmarks"]["elbow_wrist"][0] > 0
    assert observation["measurements"]["shoulder_elbow"]["source"] == "image landmarks"
    assert observation["measurements"]["hip_knee"]["status"] == "inferred from calibration prior"
    assert observation["views"][0]["landmarks"]["elbow_wrist"][1] == 0.8


def test_body_observation_rejects_projected_spans_beyond_calibrated_bounds():
    observation = build_character.body_observation(
        image_size=(1000, 800),
        landmarks={
            "left_shoulder": (400, 200, 0.95), "left_elbow": (200, 320, 0.9),
            "left_wrist": (100, 500, 0.8), "left_hip": (430, 470, 0.9),
            "right_hip": (570, 470, 0.9), "left_knee": (450, 700, 0.9),
            "right_knee": (550, 700, 0.9),
        },
        calibration={"body_height_cm": 178, "visible_height_fraction": 0.78,
                     "relative_anatomy_bounds": 0.15,
                     "template_priors_m": {"shoulder_elbow": 0.31, "elbow_wrist": 0.255,
                                            "hip_knee": 0.446, "knee_ankle": 0.429}},
    )

    assert observation["measurements"]["shoulder_elbow"]["status"] == "inferred from calibration prior"
    assert observation["measurements"]["shoulder_elbow"]["reason"] == "projected span exceeds calibrated bound"
    assert "shoulder_elbow" not in observation["views"][0]["landmarks"]


def test_parts_only_build_skips_assembly_and_writes_json_evidence(tmp_path, resources, monkeypatch):
    image = make_image(tmp_path / "hero.png")
    job = build_character.load_job(image, tmp_path / "build", resources, None, parts_only=True)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if "human_body/build.py" in " ".join(command):
            Path(command[-1], "Body.blend").touch()
            Path(command[-1], "fit.json").write_text("{}")
        if "human_face.build" in " ".join(command):
            target = Path(command[command.index("--output-dir") + 1])
            (target / "Face.blend").touch()
            (target / "fit.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(build_character.subprocess, "run", run)
    monkeypatch.setattr(build_character, "detect_face_crop", lambda *args: {
        "crop_xyxy_px": [0, 0, 100, 100], "method": "test crop"})
    monkeypatch.setattr(build_character, "detect_body_landmarks", lambda *args: {
        "image_size": [100, 100], "landmarks": {"left_shoulder": [20, 20, 1], "right_shoulder": [80, 20, 1],
        "left_elbow": [10, 40, 1], "right_elbow": [90, 40, 1], "left_wrist": [5, 60, 1],
        "right_wrist": [95, 60, 1]}})
    build_character.run_job(job)

    assert len(calls) == 2
    assert all("human_assembly" not in " ".join(command) for command in calls)
    assert all("human_transfer" not in " ".join(command) for command in calls)
    assert not (job.output_dir / "transfer").exists()
    assert (job.output_dir / "body" / "Body.blend").parent.is_dir()
    evidence = json.loads((job.output_dir / "build-evidence.json").read_text())
    assert evidence["mode"] == "parts-only"
    assert evidence["transfer"] is None
    assert evidence["outputs"]["transfer"] is None
    assert evidence["calibration_source"] == str(
        (build_character.ROOT / "recipes/people/human-body-calibration.json").resolve())
    assert evidence["face"]["source_image"] == str(image.resolve())
    assert evidence["body"]["measured_vs_inferred"]



def test_full_build_transfers_face_onto_continuous_body_and_requires_transfer_artifacts(tmp_path, resources, monkeypatch):
    image = make_image(tmp_path / "hero.png")
    job = build_character.load_job(image, tmp_path / "build", resources, None)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if "human_body/build.py" in " ".join(command):
            Path(command[-1], "Body.blend").touch()
            Path(command[-1], "fit.json").write_text("{}")
        if "human_face.build" in " ".join(command):
            target = Path(command[command.index("--output-dir") + 1])
            (target / "Face.blend").touch()
            (target / "fit.json").write_text("{}")
        if "human_transfer.cli" in " ".join(command):
            target = Path(command[command.index("--output-dir") + 1])
            (target / "Human.blend").touch()
            (target / "audit.json").write_text(json.dumps(_transfer_audit()))
            (target / "transfer-report.json").write_text(json.dumps({"donor": {"keys": 53}}))
            (target / "comparison.png").touch()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(build_character.subprocess, "run", run)
    monkeypatch.setattr(build_character, "detect_face_crop", lambda *args: {
        "crop_xyxy_px": [0, 0, 100, 100], "method": "test crop"})
    monkeypatch.setattr(build_character, "detect_body_landmarks", lambda *args: {
        "image_size": [100, 100], "landmarks": {"left_shoulder": [20, 20, 1], "right_shoulder": [80, 20, 1],
        "left_elbow": [10, 40, 1], "right_elbow": [90, 40, 1], "left_wrist": [5, 60, 1],
        "right_wrist": [95, 60, 1]}})
    build_character.run_job(job)

    assert len(calls) == 3
    assert all("human_assembly" not in " ".join(command) for command in calls)
    transfer = calls[-1]
    assert "human_transfer.cli" in " ".join(transfer)
    assert transfer[transfer.index("--body") + 1] == str(job.output_dir / "body" / "Body.blend")
    assert transfer[transfer.index("--face") + 1] == str(job.output_dir / "face" / "Face.blend")
    assert transfer[transfer.index("--output-dir") + 1] == str(job.output_dir / "transfer")
    assert transfer[transfer.index("--reference") + 1] == str(image.resolve())
    assert transfer[transfer.index("--detector") + 1] == str(resources / "models/mediapipe/face_landmarker.task")
    assert transfer[transfer.index("--blender") + 1] == str(resources / "blender/blender")
    assert transfer[transfer.index("--blender-user-resources") + 1] == str(resources / "blender_user")
    assert (job.output_dir / "transfer" / "Human.blend").is_file()
    assert (job.output_dir / "transfer" / "audit.json").is_file()
    assert (job.output_dir / "transfer" / "transfer-report.json").is_file()
    assert (job.output_dir / "transfer" / "comparison.png").is_file()
    evidence = json.loads((job.output_dir / "build-evidence.json").read_text())
    assert evidence["mode"] == "transferred"
    assert evidence["transfer"]["audit"] == str(job.output_dir / "transfer" / "audit.json")
    assert evidence["transfer"]["report"] == str(job.output_dir / "transfer" / "transfer-report.json")
    assert evidence["transfer"]["passed"] is True
    assert evidence["transfer"]["checks"] == 17
    assert evidence["transfer"]["keys"] == 53
    assert evidence["outputs"]["transfer"] == str(job.output_dir / "transfer" / "Human.blend")
    assert "assembly" not in evidence
    assert "assembly" not in evidence["outputs"]


def _transfer_audit(passed=True, keys=53, check_count=17):
    checks = [{"name": "expression keys present at zero", "passed": passed, "keys": keys, "missing": []}]
    checks += [{"name": f"check {i}", "passed": passed} for i in range(1, check_count)]
    return {"format": "human-transfer-audit-v1", "passed": passed, "checks": checks}


def test_full_build_rejects_transfer_audit_that_did_not_pass(tmp_path, resources, monkeypatch):
    image = make_image(tmp_path / "hero.png")
    captured = []
    _fake_build_subprocess(monkeypatch, captured, audit=_transfer_audit(passed=False))
    job = build_character.load_job(image, tmp_path / "build", resources, None)
    with pytest.raises(RuntimeError, match="transfer audit"):
        build_character.run_job(job)


def test_full_build_rejects_transfer_audit_without_53_keys(tmp_path, resources, monkeypatch):
    image = make_image(tmp_path / "hero.png")
    captured = []
    _fake_build_subprocess(monkeypatch, captured, audit=_transfer_audit(keys=52))
    job = build_character.load_job(image, tmp_path / "build", resources, None)
    with pytest.raises(RuntimeError, match="53"):
        build_character.run_job(job)


def test_full_build_rejects_transfer_audit_with_wrong_check_count(tmp_path, resources, monkeypatch):
    image = make_image(tmp_path / "hero.png")
    captured = []
    _fake_build_subprocess(monkeypatch, captured, audit=_transfer_audit(check_count=16))
    job = build_character.load_job(image, tmp_path / "build", resources, None)
    with pytest.raises(RuntimeError, match="17"):
        build_character.run_job(job)


def test_source_never_invokes_bridge_assembly():
    source = (build_character.ROOT / "tools/build_character.py").read_text(encoding="utf8")
    assert "human_assembly" not in source
    assert "human_transfer.cli" in source


def test_transfer_command_uses_actual_body_and_face_outputs(tmp_path, resources):
    job = build_character.load_job(make_image(tmp_path / "hero.png"), tmp_path / "build", resources, None)
    command = build_character.transfer_command(job, job.output_dir / "body" / "Body.blend",
                                               job.output_dir / "face" / "Face.blend",
                                               job.output_dir / "transfer")
    assert command[0] == str(resources / "venv" / "bin" / "python")
    assert command[1:3] == ["-m", "human_transfer.cli"]
    assert command[command.index("--body") + 1].endswith("body/Body.blend")
    assert command[command.index("--face") + 1].endswith("face/Face.blend")
    assert command[command.index("--output-dir") + 1].endswith("transfer")
    assert command[command.index("--reference") + 1] == str(job.input_image)
    assert command[command.index("--detector") + 1] == str(job.dependencies.face_detector)
    assert command[command.index("--blender-user-resources") + 1] == str(resources / "blender_user")


def _fake_build_subprocess(monkeypatch, captured, audit=None):
    def run(command, **kwargs):
        captured.append(list(command))
        joined = " ".join(command)
        if "human_body/build.py" in joined:
            captured.append(("body_config", json.loads(Path(command[-2]).read_text())))
            Path(command[-1], "Body.blend").touch()
            Path(command[-1], "fit.json").write_text("{}")
        elif "human_face.build" in joined:
            target = Path(command[command.index("--output-dir") + 1])
            (target / "Face.blend").touch()
            (target / "fit.json").write_text("{}")
        elif "human_transfer.cli" in joined:
            target = Path(command[command.index("--output-dir") + 1])
            (target / "Human.blend").touch()
            (target / "audit.json").write_text(json.dumps(audit if audit is not None else _transfer_audit()))
            (target / "transfer-report.json").write_text(json.dumps({"donor": {"keys": 53}}))
            (target / "comparison.png").touch()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(build_character.subprocess, "run", run)
    monkeypatch.setattr(build_character, "detect_face_crop", lambda *args: {
        "crop_xyxy_px": [0, 0, 100, 100], "method": "test crop"})
    monkeypatch.setattr(build_character, "detect_body_landmarks", lambda *args: {
        "image_size": [100, 100], "landmarks": {"left_shoulder": [20, 20, 1], "right_shoulder": [80, 20, 1],
        "left_elbow": [10, 40, 1], "right_elbow": [90, 40, 1], "left_wrist": [5, 60, 1],
        "right_wrist": [95, 60, 1]}})

def test_commander_profile_carries_armfix_morphology_pose_and_transfer():
    profile = json.loads((build_character.ROOT / "recipes/people/commander.json").read_text())
    body = profile["body"]
    assert body["sex"] == "male"
    assert body["age_years"] == 35
    assert body["build"] == "athletic muscular broad-shouldered"
    assert body["macros"] == {"gender": 1.0, "muscle": 0.78, "weight": 0.42, "proportions": 0.52}
    assert profile["template_priors_m"] == {
        "shoulder_elbow": 0.31, "elbow_wrist": 0.255, "hip_knee": 0.446, "knee_ankle": 0.429}
    assert profile["relative_anatomy_bounds"] == 0.15
    arms = profile["reference_arms"]
    assert set(arms) == {"l", "r"}
    for side, elbow_uv, wrist_uv, elbow_depth, wrist_depth, roll, fingers, thumb in (
            ("l", [0.5482, 0.5409], [-0.1722, 0.4313], -0.2, -0.26, 0.0, 0.3, 0.25),
            ("r", [-0.5344, 0.5509], [0.2195, 0.4742], -0.16, -0.16, 0.3, 0.45, 0.0)):
        spec = arms[side]
        assert spec["front"] == "-Y"
        assert spec["forearm_roll_radians"] == roll
        assert spec["finger_curl_radians"] == fingers
        assert spec["thumb_curl_radians"] == thumb
        assert spec["image_landmarks"]["elbow"]["uv"] == elbow_uv
        assert spec["image_landmarks"]["wrist"]["uv"] == wrist_uv
        assert spec["image_landmarks"]["depth_m"] == {"elbow": elbow_depth, "wrist": wrist_depth}
        assert spec["image_landmarks"]["depth_weight"] == 1.0
    assert profile["render_views"] == [
        {"image": "front.png", "center_z": 1.30, "ortho_scale": 1.00, "yaw_radians": 0.0},
        {"image": "quarter.png", "center_z": 1.30, "ortho_scale": 1.08, "yaw_radians": 0.48}]
    assert "assembly" not in profile
    assert profile["transfer"] == {}
    assert profile["face"]["identity_prior"] == 1.0
    assert profile["face"]["identity_coefficient_bound_sd"] == 3.0


def test_syreen_profile_does_not_inherit_commander_armfix():
    profile = json.loads((build_character.ROOT / "recipes/people/syreen.json").read_text())
    assert "reference_arms" not in profile
    assert "macros" not in profile.get("body", {})
    assert profile.get("body", {}).get("sex") == "neutral"
    assert "assembly" not in profile
    assert profile.get("transfer") == {}


def test_body_config_uses_profile_morphology_pose_and_priors(tmp_path, resources, monkeypatch):
    image_dir = tmp_path / "commander"
    image_dir.mkdir()
    from PIL import Image
    Image.new("RGB", (100, 100), (128, 128, 128)).save(image_dir / "hero.png")
    image = image_dir / "hero.png"
    captured = []
    _fake_build_subprocess(monkeypatch, captured)
    job = build_character.load_job(image, tmp_path / "build", resources, None, parts_only=True)
    build_character.run_job(job)
    configs = [entry[1] for entry in captured if isinstance(entry, tuple) and entry[0] == "body_config"]
    assert len(configs) == 1
    config = configs[0]
    profile = json.loads((build_character.ROOT / "recipes/people/commander.json").read_text())
    assert config["body"] == profile["body"]
    assert config["template_priors_m"] == profile["template_priors_m"]
    assert config["relative_anatomy_bounds"] == profile["relative_anatomy_bounds"]
    assert config["reference_arms"] == profile["reference_arms"]
    assert config["render_views"] == profile["render_views"]
    assert config["training_identity"] == "commander"
    assert config["views"][0]["identity"] == config["training_identity"]
    assert "reference_controls" not in config
    evidence = json.loads((job.output_dir / "build-evidence.json").read_text())
    assert evidence["body"]["profile_body"] == profile["body"]
    assert evidence["body"]["reference_arms"] == profile["reference_arms"]
    assert evidence["body"]["render_views"] == profile["render_views"]


def test_face_build_passes_bounded_identity_prior_from_profile(tmp_path, resources, monkeypatch):
    image = make_image(tmp_path / "hero.png")
    captured = []
    _fake_build_subprocess(monkeypatch, captured)
    job = build_character.load_job(image, tmp_path / "build", resources, None, parts_only=True)
    job = job.__class__(job.input_image, job.output_dir, job.resources, job.dependencies,
                        {"face": {"identity_prior": 1.0, "identity_coefficient_bound_sd": 3.0}}, True)
    build_character.run_job(job)
    face_calls = [c for c in captured if isinstance(c, list) and "human_face.build" in " ".join(c)]
    assert len(face_calls) == 1
    assert face_calls[0][face_calls[0].index("--identity-prior") + 1] == "1.0"
    # The 3.0 SD bound is the face fitter's fixed default (fit_commander.py);
    # build_character records it in evidence but does not pass a flag the
    # human_face.build CLI does not accept.
    assert "--identity-coefficient-bound-sd" not in face_calls[0]
    evidence = json.loads((job.output_dir / "build-evidence.json").read_text())
    assert evidence["face"]["identity_coefficient_bound_sd"] == 3.0


def test_transfer_uses_actual_parts_and_input_image_as_reference(tmp_path, resources, monkeypatch):
    image = make_image(tmp_path / "hero.png")
    captured = []
    _fake_build_subprocess(monkeypatch, captured)
    job = build_character.load_job(image, tmp_path / "build", resources, None)
    job = job.__class__(job.input_image, job.output_dir, job.resources, job.dependencies,
                        {"transfer": {}}, False)
    build_character.run_job(job)
    transfer_calls = [c for c in captured if isinstance(c, list) and "human_transfer.cli" in " ".join(c)]
    assert len(transfer_calls) == 1
    assert transfer_calls[0][transfer_calls[0].index("--reference") + 1] == str(image.resolve())
    assert transfer_calls[0][transfer_calls[0].index("--detector") + 1] == str(
        resources / "models/mediapipe/face_landmarker.task")
    assert transfer_calls[0][transfer_calls[0].index("--blender") + 1] == str(resources / "blender/blender")
    evidence = json.loads((job.output_dir / "build-evidence.json").read_text())
    assert evidence["transfer"]["reference"] == str(image.resolve())
    assert evidence["transfer"]["passed"] is True
    assert evidence["outputs"]["transfer"] == str(job.output_dir / "transfer" / "Human.blend")


def test_transfer_profile_config_and_reference_crops_pass_through(tmp_path, resources, monkeypatch):
    image = make_image(tmp_path / "hero.png")
    captured = []
    _fake_build_subprocess(monkeypatch, captured)
    job = build_character.load_job(image, tmp_path / "build", resources, None)
    job = job.__class__(job.input_image, job.output_dir, job.resources, job.dependencies,
                        {"transfer": {"config": "recipes/people/transfer-commander.json",
                                      "reference_crops": "10,20,30,40;50,60,70,80"}}, False)
    build_character.run_job(job)
    transfer_calls = [c for c in captured if isinstance(c, list) and "human_transfer.cli" in " ".join(c)]
    assert len(transfer_calls) == 1
    assert transfer_calls[0][transfer_calls[0].index("--config") + 1] == str(
        (build_character.ROOT / "recipes/people/transfer-commander.json").resolve())
    assert transfer_calls[0][transfer_calls[0].index("--reference-crops") + 1] == "10,20,30,40;50,60,70,80"
    evidence = json.loads((job.output_dir / "build-evidence.json").read_text())
    assert evidence["transfer"]["config"] == str(
        (build_character.ROOT / "recipes/people/transfer-commander.json").resolve())
    assert evidence["transfer"]["reference_crops"] == "10,20,30,40;50,60,70,80"



def test_output_must_be_empty_and_resources_must_be_absolute(tmp_path):
    image = tmp_path / "hero.png"
    image.touch()
    output = tmp_path / "output"
    output.mkdir()
    (output / "stale.blend").touch()

    with pytest.raises(ValueError, match="empty"):
        build_character.load_job(image, output, tmp_path, None)
    with pytest.raises(ValueError, match="absolute"):
        build_character.load_job(image, tmp_path / "fresh", Path("resources"), None)


def test_fractional_crop_rejects_invalid_bounds(tmp_path):
    image = tmp_path / "hero.png"
    image.touch()
    with pytest.raises(ValueError, match="fraction"):
        build_character.face_crop_from_fraction(image, (0.8, 0.2, 0.4, 0.9), (100, 100))


def test_profile_authored_pose_frames_pass_through_generic_body_cli(tmp_path, resources, monkeypatch):
    image = make_image(tmp_path / "hero.png")
    captured = []
    _fake_build_subprocess(monkeypatch, captured)
    job = build_character.load_job(image, tmp_path / "build", resources, None, parts_only=True)
    pose_frames = [{"name": "crossed-arms", "controls": {"upperarm_l": [0.1, 0.2, 0.3]}}]
    job = job.__class__(job.input_image, job.output_dir, job.resources, job.dependencies,
                        {"poses": pose_frames}, True)

    build_character.run_job(job)

    config = next(entry[1] for entry in captured
                  if isinstance(entry, tuple) and entry[0] == "body_config")
    assert config["poses"] == pose_frames
    evidence = json.loads((job.output_dir / "build-evidence.json").read_text())
    assert evidence["body"]["poses"] == pose_frames
