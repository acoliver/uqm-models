import hashlib
import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("build_commander", ROOT / "scripts" / "build_commander.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_recipe_is_repository_local_and_has_no_workstation_runtime_dependency():
    recipe = ROOT / "recipes/commander/station"
    assert (recipe / "performance.py").is_file()
    assert (recipe / "encode.py").is_file()
    assert (recipe / "dental.py").is_file()
    assert (recipe / "assets/pose.png").is_file()
    assert (recipe / "assets/front.png").is_file()
    driver = (ROOT / "scripts/build_commander.py").read_text(encoding="utf-8")
    assert "/home/acoliver/projects/uqm/branch-1" not in driver
    assert "scratch/human-lab" not in driver
    for path in recipe.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "commander-mhr" not in source
        assert "os.chdir" not in source


def test_verify_accepts_reviewed_views_and_reports_mismatches(tmp_path):
    expected = {"pilot.mp4": hashlib.sha256(b"wide").hexdigest(),
                "close.mp4": hashlib.sha256(b"close").hexdigest()}
    for name, data in (("pilot.mp4", b"wide"), ("close.mp4", b"close")):
        (tmp_path / name).write_bytes(data)
    assert MODULE.verify(tmp_path, expected) == []
    (tmp_path / "close.mp4").write_bytes(b"changed")
    assert MODULE.verify(tmp_path, expected) == ["close.mp4"]


def test_output_must_be_inside_project_and_fresh(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    destination = project / "tmp/commander-build"

    MODULE.validate_output(project, destination)
    destination.mkdir(parents=True)
    (destination / "pilot.mp4").touch()

    with pytest.raises(MODULE.BuildError, match="not fresh"):
        MODULE.validate_output(project, destination)

    with pytest.raises(MODULE.BuildError, match="inside the project"):
        MODULE.validate_output(project, tmp_path / "outside")


def test_say_synthesizes_wave_and_fresh_timed_phones(tmp_path):
    wav = tmp_path / "speech.wav"
    pcm, phones = MODULE.synthesize("Sam I am.", wav)

    assert wav.is_file() and wav.stat().st_size > 1000
    assert len(pcm) > 1000 and len(pcm) % 2 == 0
    assert phones
    assert all(len(phone) == 3 and phone[0] for phone in phones)
    assert phones[0][1] == 0
    assert all(0 <= start < end for _, start, end in phones)
    assert phones[-1][2] <= len(pcm) / (2 * 11025)
    assert {phone for phone, _, _ in phones} & {"S", "AE", "M", "AY"}
    other_pcm, other_phones = MODULE.synthesize("A second short line.", tmp_path / "other.wav")
    assert other_pcm and other_phones
    assert other_phones != phones


def test_say_cli_is_separate_from_reviewed_voice_replay():
    import inspect

    parameters = inspect.signature(MODULE.build_say).parameters
    assert {"text", "destination", "ffmpeg"} <= set(parameters)
    assert "--say" in inspect.getsource(MODULE.main)

def test_assemble_views_with_only_the_recipe_inputs(tmp_path):
    """The portable recipe must not depend on a saved station composite."""
    import os
    import shutil
    import subprocess
    import sys

    voice = os.environ.get('UQM_VOICE_FILE')
    ffmpeg = os.environ.get('FFMPEG') or shutil.which('ffmpeg')
    if not voice or not ffmpeg:
        pytest.skip('set UQM_VOICE_FILE and FFMPEG for the two-view production replay')
    project = tmp_path / 'pilot'
    recipe = Path('recipes/commander/station')
    paths = ['scripts/build_commander.py', 'characters/races/commander/hero.png',
             'tools/human_face/speech.py', 'tools/human_face/station_uniform.py']
    paths.extend(recipe / name for name in ['performance.py', 'dental.py', 'encode.py'])
    paths.extend(recipe / 'assets' / name for name in ['catalog.json', 'commander-001.json',
                 'front.png', 'pose.png', 'window.png', 'oral.npz'])
    for relative in paths:
        (project / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, project / relative)
    python = os.environ.get('COMMANDER_PYTHON', sys.executable)
    subprocess.run([python, '-I', '-B', str(project / paths[0]), '--voice', voice,
                    '--ffmpeg', ffmpeg, '--output', str(project / 'tmp/views')], check=True)
    assert MODULE.verify(project / 'tmp/views') == []
