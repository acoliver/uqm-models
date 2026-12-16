from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "import_sources.py"
SPEC = importlib.util.spec_from_file_location("tested_import_sources", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
import_sources = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = import_sources
SPEC.loader.exec_module(import_sources)


def test_import_and_offline_verification_follow_current_source_manifest(tmp_path: Path, monkeypatch):
    model_root = tmp_path / "models"
    core_root = tmp_path / "core"
    model_root.mkdir()
    source_paths = [
        ("characters/races/arilou/video.mp4", "tmp/3d/races/arilou/video.mp4", b"video"),
        ("characters/commander/source/Commander_Speaking.blend", "tmp/3d/scratch/commander/tailored_speech_01/Commander_Speaking.blend", b"scene"),
    ]
    records = []
    for destination, source, data in source_paths:
        original = core_root / source
        original.parent.mkdir(parents=True, exist_ok=True)
        original.write_bytes(data)
        records.append({"path": destination, "source": source, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    manifest = model_root / "manifests/sources.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(records, indent=2) + "\n")
    monkeypatch.setattr(import_sources, "M", model_root)

    imported = import_sources.import_assets(core_root)

    assert imported == records
    assert all((model_root / row["path"]).read_bytes() == data for row, (_, _, data) in zip(records, source_paths))
    import_sources.verify_offline()
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--check", "--core-root", str(core_root)])
    import_sources.main()


def test_import_checks_manifest_source_mapping_and_expected_bytes(tmp_path: Path, monkeypatch):
    model_root = tmp_path / "models"
    core_root = tmp_path / "core"
    model_root.mkdir()
    source = "tmp/3d/races/arilou/video.mp4"
    original = core_root / source
    original.parent.mkdir(parents=True)
    original.write_bytes(b"different")
    row = {"path": "characters/races/arilou/video.mp4", "source": source, "bytes": 4, "sha256": hashlib.sha256(b"good").hexdigest()}
    manifest = model_root / "manifests/sources.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps([row]))
    monkeypatch.setattr(import_sources, "M", model_root)

    try:
        import_sources.import_assets(core_root)
    except ValueError as error:
        assert "original source differs" in str(error)
    else:
        raise AssertionError("changed source unexpectedly imported")


def test_import_supports_all_character_trees_and_rejects_paths_outside_roots(tmp_path: Path, monkeypatch):
    model_root = tmp_path / "models"
    core_root = tmp_path / "core"
    model_root.mkdir()
    rows = [
        {"path": "characters/commander/reviews/review.png", "source": "tmp/3d/reviews/review.png", "bytes": 4, "sha256": hashlib.sha256(b"data").hexdigest()},
        {"path": "characters/commander/speech/take.blend", "source": "tmp/3d/speech/take.blend", "bytes": 4, "sha256": hashlib.sha256(b"data").hexdigest()},
    ]
    for row in rows:
        source = core_root / row["source"]
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"data")
    manifest = model_root / "manifests/sources.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(rows))
    monkeypatch.setattr(import_sources, "M", model_root)

    assert import_sources.import_assets(core_root) == rows
    import_sources.verify_offline()
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--check", "--core-root", str(core_root)])
    import_sources.main()

    for field, value in (("source", "outside/file"), ("path", "elsewhere/file"), ("source", "../escape"), ("path", "../escape")):
        malicious = [dict(rows[0], **{field: value})]
        manifest.write_text(json.dumps(malicious))
        try:
            import_sources.source_records()
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted unsafe manifest {field}: {value}")


def test_offline_verification_rejects_unmanifested_files_anywhere_under_characters(tmp_path: Path, monkeypatch):
    model_root = tmp_path / "models"
    model_root.mkdir()
    manifest = model_root / "manifests/sources.json"
    manifest.parent.mkdir(parents=True)
    listed = model_root / "characters/races/seed/data.bin"
    listed.parent.mkdir(parents=True)
    listed.write_bytes(b"listed")
    manifest.write_text(json.dumps([{"path": "characters/races/seed/data.bin", "source": "tmp/3d/data.bin", "bytes": 6, "sha256": hashlib.sha256(b"listed").hexdigest()}]))
    extra = model_root / "characters/commander/reviews/extra.png"
    extra.parent.mkdir(parents=True)
    extra.write_bytes(b"extra")
    monkeypatch.setattr(import_sources, "M", model_root)

    try:
        import_sources.verify_offline()
    except ValueError as error:
        assert "unmanifested" in str(error)
    else:
        raise AssertionError("unmanifested characters asset unexpectedly verified")
