import hashlib
import json
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import artifacts


def setup_manifest(tmp_path, monkeypatch, paths):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "version": 1,
        "release": "v0.1.0",
        "repository": "acoliver/uqm-models",
        "source_root": "",
        "groups": {"sample": {"archive": "sample.zip", "paths": paths}},
    }))
    monkeypatch.setattr(artifacts, "MANIFEST", manifest_path)
    return manifest_path


def test_build_verify_and_restore_deduplicates_aliases(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "race").mkdir(parents=True)
    (source / "scratch").mkdir()
    payload = b"same deterministic asset\n"
    (source / "race" / "clip.mp4").write_bytes(payload)
    (source / "scratch" / "copy.mp4").write_bytes(payload)
    setup_manifest(tmp_path, monkeypatch, ["race/clip.mp4", "scratch/copy.mp4"])
    bundle = tmp_path / "bundle"

    artifacts.build(source, bundle)

    document, sums = artifacts.inspect_bundle(bundle)
    group = document["groups"]["sample"]
    assert group["source_paths"] == 2
    assert group["unique_assets"] == 1
    assert len(sums) == 1
    assert group["sha256"] == sums["sample.zip"]
    with zipfile.ZipFile(bundle / "sample.zip") as archive:
        assert archive.namelist() == ["tmp/3d/race/clip.mp4"]
    destination = tmp_path / "restored"
    assert artifacts.restore(bundle, destination) == 2
    assert (destination / "tmp/3d/race/clip.mp4").read_bytes() == payload
    assert (destination / "tmp/3d/scratch/copy.mp4").read_bytes() == payload
    with pytest.raises(artifacts.ArtifactError, match="overwrite"):
        artifacts.restore(bundle, destination)


def test_restore_rejects_corrupt_archive_before_writing(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "asset.blend").write_bytes(b"blend bytes")
    setup_manifest(tmp_path, monkeypatch, ["asset.blend"])
    bundle = tmp_path / "bundle"
    artifacts.build(source, bundle)
    with (bundle / "sample.zip").open("ab") as archive:
        archive.write(b"corrupt")

    destination = tmp_path / "restore"
    with pytest.raises(artifacts.ArtifactError, match="checksum mismatch"):
        artifacts.restore(bundle, destination)
    assert not destination.exists()


def test_verify_checks_committed_archive_hash_not_only_downloaded_sums(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "asset.blend").write_bytes(b"trusted asset")
    setup_manifest(tmp_path, monkeypatch, ["asset.blend"])
    bundle = tmp_path / "bundle"
    artifacts.build(source, bundle)

    archive_path = bundle / "sample.zip"
    archive_path.write_bytes(archive_path.read_bytes() + b"tampered")
    downloaded_hash = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    (bundle / "SHA256SUMS").write_text(f"{downloaded_hash}  sample.zip\n")

    with pytest.raises(artifacts.ArtifactError, match="committed archive checksum mismatch"):
        artifacts.inspect_bundle(bundle)


def test_verify_rejects_traversal_manifest_path(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    setup_manifest(tmp_path, monkeypatch, ["../escape.mp4"])
    with pytest.raises(artifacts.ArtifactError, match="unsafe archive path"):
        artifacts.build(source, tmp_path / "bundle")


def test_verify_rejects_symlink_zip_member(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    asset = source / "asset.blend"
    asset.write_bytes(b"data")
    setup_manifest(tmp_path, monkeypatch, ["asset.blend"])
    bundle = tmp_path / "bundle"
    artifacts.build(source, bundle)
    archive_path = bundle / "sample.zip"
    info = zipfile.ZipInfo("tmp/3d/asset.blend")
    info.create_system = 3
    info.external_attr = (0o120777 << 16)
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(info, "../../outside")
    archive_digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    manifest = json.loads(artifacts.MANIFEST.read_text())
    manifest["groups"]["sample"]["sha256"] = archive_digest
    artifacts.MANIFEST.write_text(json.dumps(manifest))
    (bundle / "SHA256SUMS").write_text(f"{archive_digest}  sample.zip\n")

    with pytest.raises(artifacts.ArtifactError, match="non-regular"):
        artifacts.inspect_bundle(bundle)


def test_restore_refuses_symlinked_destination_parent(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "clip.mp4").write_bytes(b"video")
    setup_manifest(tmp_path, monkeypatch, ["clip.mp4"])
    bundle = tmp_path / "bundle"
    artifacts.build(source, bundle)
    destination = tmp_path / "restore"
    destination.mkdir()
    external = tmp_path / "outside"
    external.mkdir()
    (destination / "tmp").symlink_to(external, target_is_directory=True)

    with pytest.raises(artifacts.ArtifactError, match="symlink"):
        artifacts.restore(bundle, destination)
    assert list(external.iterdir()) == []
