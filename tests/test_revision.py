from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "record_revision.py"
MAX_BYTES = 100 * 1024 * 1024


def run(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_TERMINAL_PROMPT="0",
    )
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--repo", str(repo), *args],
        cwd=repo,
        env=env,
        text=True,
        capture_output=True,
    )


def glb(payload: bytes = b"new model") -> bytes:
    return b"glTF" + struct.pack("<II", 2, len(payload) + 12) + payload


def fixture(tmp_path: Path, paths: tuple[str, ...] = ("characters/races/test/model.glb",)) -> tuple[Path, list[dict[str, object]]]:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    records = []
    for relative in paths:
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(glb(b"original"))
        records.append({
            "path": relative,
            "source": "tmp/3d/races/original/model.glb",
            "bytes": len(glb(b"original")),
            "sha256": hashlib.sha256(glb(b"original")).hexdigest(),
        })
    manifest = repo / "manifests/sources.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(records, indent=2) + "\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "seed"],
        cwd=repo,
        check=True,
    )
    return repo, records


def test_updates_only_named_manifest_metadata_and_preserves_provenance(tmp_path: Path):
    repo, records = fixture(tmp_path)
    relative = str(records[0]["path"])
    edited = glb(b"deliberate edit")
    (repo / relative).write_bytes(edited)
    before = json.loads((repo / "manifests/sources.json").read_text())

    result = run(repo, relative)

    assert result.returncode == 0, result.stdout + result.stderr
    after = json.loads((repo / "manifests/sources.json").read_text())
    assert after[0]["path"] == before[0]["path"]
    assert after[0]["source"] == before[0]["source"]
    assert after[0]["bytes"] == len(edited)
    assert after[0]["sha256"] == hashlib.sha256(edited).hexdigest()
    assert after[1:] == before[1:]
    assert (repo / relative).read_bytes() == edited


@pytest.mark.parametrize("relative,edited", [
    ("characters/races/arilou/video.mp4", b"\x00\x00\x00\x18ftypisomupdated video bytes"),
    ("characters/commander/source/Commander_Speaking.blend", b"BLENDER-v405updated blend bytes"),
])
def test_updates_named_media_without_changing_its_stable_path(tmp_path: Path, relative: str, edited: bytes):
    repo, _ = fixture(tmp_path, (relative,))
    asset = repo / relative
    original = b"\x00\x00\x00\x18ftypisomoriginal media bytes" if relative.endswith(".mp4") else b"BLENDER-v405original media bytes"
    asset.write_bytes(original)
    records = json.loads((repo / "manifests/sources.json").read_text())
    records[0]["bytes"] = len(original)
    records[0]["sha256"] = hashlib.sha256(original).hexdigest()
    (repo / "manifests/sources.json").write_text(json.dumps(records, indent=2) + "\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "media paths"], cwd=repo, check=True)
    asset.write_bytes(edited)
    before = json.loads((repo / "manifests/sources.json").read_text())

    result = run(repo, relative)

    assert result.returncode == 0, result.stdout + result.stderr
    after = json.loads((repo / "manifests/sources.json").read_text())
    assert after[0]["path"] == relative
    assert after[0]["source"] == before[0]["source"]
    assert after[0]["bytes"] == len(edited)
    assert after[0]["sha256"] == hashlib.sha256(edited).hexdigest()
    assert asset.read_bytes() == edited


def test_requires_explicit_existing_tracked_stable_glb(tmp_path: Path):
    repo, _ = fixture(tmp_path)
    outside_manifest = repo / "characters/races/test/other.glb"
    outside_manifest.write_bytes(glb())
    unknown = run(repo, "characters/races/test/other.glb")
    traversal = run(repo, "../escape/model.glb")
    numbered = run(repo, "characters/races/test/model-2.glb")
    assert unknown.returncode != 0
    assert traversal.returncode != 0
    assert numbered.returncode != 0


@pytest.mark.parametrize("relative,data", [
    ("characters/commander/source/Commander_Speaking.blend", b"not blend"),
    ("characters/commander/source/Commander_Speaking.blend", b"BLENDER-v4"),
    ("characters/races/arilou/video.mp4", b"not an mp4"),
])
def test_rejects_invalid_media_headers_without_manifest_change(tmp_path: Path, relative: str, data: bytes):
    repo, _ = fixture(tmp_path, (relative,))
    (repo / relative).write_bytes(data)
    manifest = repo / "manifests/sources.json"
    before = manifest.read_bytes()
    result = run(repo, relative)
    assert result.returncode != 0
    assert manifest.read_bytes() == before

@pytest.mark.parametrize("data", [
    b"BLENDER-v405raw scene",
    b"\x28\xb5\x2f\xfd\x00\x00\x00\x00\x00\x00\x00\x00BLENDER-v405zstd scene",
    gzip.compress(b"BLENDER-v405gzip scene"),
])
def test_accepts_raw_zstd_and_gzip_blender_headers(tmp_path: Path, data: bytes):
    relative = "characters/commander/source/Commander_Speaking.blend"
    repo, _ = fixture(tmp_path, (relative,))
    (repo / relative).write_bytes(data)

    result = run(repo, relative)

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("data", [b"not a glb", b"glTF\x01\x00\x00\x00\x08\x00\x00\x00", b"glTF\x02\x00\x00\x00\xff\xff\xff\xff"])
def test_rejects_invalid_glb_header_without_manifest_change(tmp_path: Path, data: bytes):
    repo, records = fixture(tmp_path)
    relative = str(records[0]["path"])
    (repo / relative).write_bytes(data)
    manifest = repo / "manifests/sources.json"
    before = manifest.read_bytes()

    result = run(repo, relative)

    assert result.returncode != 0
    assert manifest.read_bytes() == before


def test_rejects_symlinked_asset_and_symlinked_parent(tmp_path: Path):
    repo, records = fixture(tmp_path)
    relative = str(records[0]["path"])
    asset = repo / relative
    real = repo / "real.glb"
    real.write_bytes(glb())
    asset.unlink()
    asset.symlink_to(real)
    result = run(repo, relative)
    assert result.returncode != 0

    asset.unlink()
    parent = asset.parent
    parent.rename(repo / "real-parent")
    parent.symlink_to(repo / "real-parent", target_is_directory=True)
    result = run(repo, relative)
    assert result.returncode != 0


def test_rejects_lfs_and_oversized_files(tmp_path: Path):
    repo, records = fixture(tmp_path)
    relative = str(records[0]["path"])
    asset = repo / relative
    asset.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    assert run(repo, relative).returncode != 0
    with asset.open("wb") as stream:
        stream.truncate(MAX_BYTES)
    assert run(repo, relative).returncode != 0


def test_verify_history_checks_all_twenty_git_blobs_offline(tmp_path: Path):
    paths = tuple(f"characters/races/race{i}/model.glb" for i in range(20))
    repo, _ = fixture(tmp_path, paths)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    entries = []
    for relative in paths:
        data = (repo / relative).read_bytes()
        entries.append({"source": "races/_old/model.glb", "path": relative, "sha256": hashlib.sha256(data).hexdigest()})
    history = repo / "manifests/history.json"
    history.write_text(json.dumps([{"commit": commit, "entries": entries}], indent=2) + "\n")
    (repo / "manifests/media-history.json").write_text("[]")
    (repo / "manifests/artifacts.json").write_text(json.dumps({"groups": {}}))
    (repo / "manifests/sources.json").write_text(json.dumps([]))

    result = run(repo, "--verify-history")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "20 historical paths" in result.stdout


def test_verify_history_reports_hash_mismatch(tmp_path: Path):
    paths = tuple(f"characters/races/race{i}/model.glb" for i in range(20))
    repo, _ = fixture(tmp_path, paths)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    entries = [{"source": "races/_old/model.glb", "path": path, "sha256": "0" * 64} for path in paths]
    history = repo / "manifests/history.json"
    history.write_text(json.dumps([{"commit": commit, "entries": entries}]))

    result = run(repo, "--verify-history")

    assert result.returncode != 0
    assert "hash mismatch" in result.stdout + result.stderr


def test_verify_history_checks_media_revisions_and_archive_coverage(tmp_path: Path):
    paths = tuple(f"characters/races/race{i}/model.glb" for i in range(20))
    repo, _ = fixture(tmp_path, paths)
    old_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    media = [
        ("characters/races/arilou/video.mp4", "tmp/3d/races/arilou/video.mp4", b"video bytes"),
        ("characters/commander/source/Commander_Speaking.blend", "tmp/3d/scratch/commander/tailored_speech_01/Commander_Speaking.blend", b"blend bytes"),
    ]
    entries = []
    for relative, source, data in media:
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        entries.append({"path": relative, "source": source, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "annotation": "permitted"})
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "media"], cwd=repo, check=True)
    media_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    old_entries = []
    for relative in paths:
        data = subprocess.check_output(["git", "show", f"{old_commit}:{relative}"], cwd=repo)
        old_entries.append({"source": "races/_old/model.glb", "path": relative, "sha256": hashlib.sha256(data).hexdigest()})
    (repo / "manifests/history.json").write_text(json.dumps([{"commit": old_commit, "entries": old_entries}]))
    (repo / "manifests/media-history.json").write_text(json.dumps([{"commit": media_commit, "entries": entries}]))
    (repo / "manifests/artifacts.json").write_text(json.dumps({"groups": {"media": {"assets": [{"sha256": entry["sha256"], "size": entry["bytes"]} for entry in entries]}}}))
    (repo / "manifests/sources.json").write_text(json.dumps([{key: entry[key] for key in ("path", "source", "sha256", "bytes")} for entry in entries]))

    result = run(repo, "--verify-history")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "20 historical paths" in result.stdout
    assert "2 media revisions" in result.stdout

    media_path = repo / media[0][0]
    later = b"\x00\x00\x00\x18ftypisomsecond media edit"
    media_path.write_bytes(later)
    subprocess.run(["git", "add", media[0][0]], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "later media revision"], cwd=repo, check=True)
    edited = run(repo, media[0][0])
    assert edited.returncode == 0, edited.stdout + edited.stderr
    verify = run(repo, "--verify-history")
    assert verify.returncode == 0, verify.stdout + verify.stderr


def test_verify_history_requires_every_archived_hash(tmp_path: Path):
    paths = tuple(f"characters/races/race{i}/model.glb" for i in range(20))
    repo, _ = fixture(tmp_path, paths)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    old_entries = []
    for relative in paths:
        data = (repo / relative).read_bytes()
        old_entries.append({"source": "races/_old/model.glb", "path": relative, "sha256": hashlib.sha256(data).hexdigest()})
    (repo / "manifests/history.json").write_text(json.dumps([{"commit": commit, "entries": old_entries}]))
    (repo / "manifests/media-history.json").write_text("[]")
    (repo / "manifests/artifacts.json").write_text(json.dumps({"groups": {"media": {"assets": [{"sha256": "1" * 64, "size": 12}]}}}))
    result = run(repo, "--verify-history")
    assert result.returncode != 0
    assert "coverage" in result.stdout + result.stderr