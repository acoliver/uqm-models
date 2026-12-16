#!/usr/bin/env python3
"""Record deliberate edits to stable media paths and verify reconstructed history."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import tempfile
import zlib

M = Path(__file__).resolve().parents[1]
_IMPORT_SPEC = importlib.util.spec_from_file_location("import_sources", M / "scripts/import_sources.py")
if _IMPORT_SPEC is None or _IMPORT_SPEC.loader is None:
    raise ImportError("cannot load import_sources.py")
import_sources = importlib.util.module_from_spec(_IMPORT_SPEC)
sys.modules[_IMPORT_SPEC.name] = import_sources
_IMPORT_SPEC.loader.exec_module(import_sources)

HISTORY_COUNT = 20
GLB_NAMES = {"model.glb", "props.glb"}
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
COMMIT_RE = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")


def repo_root(value: str | None) -> Path:
    root = Path(value).resolve() if value else M.resolve()
    if not root.is_dir():
        raise ValueError(f"repository root is not a directory: {root}")
    return root


def safe_file(root: Path, relative: object, *, regular: bool = True) -> Path:
    value = import_sources.safe_manifest_path(relative)
    path = root / value
    if not path.resolve(strict=False).is_relative_to(root):
        raise ValueError(f"path escapes repository: {value}")
    if import_sources.has_symlink_component(path, root):
        raise ValueError(f"path contains a symlink: {value}")
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError as error:
        raise ValueError(f"path does not exist: {value}") from error
    if regular and not stat.S_ISREG(mode):
        raise ValueError(f"path is not a regular file: {value}")
    return path


def valid_glb(path: Path) -> None:
    import_sources.validate_source(path)
    size = path.stat().st_size
    if size < 12:
        raise ValueError(f"invalid GLB header: {path}")
    with path.open("rb") as stream:
        header = stream.read(12)
    magic, version, declared_size = header[:4], int.from_bytes(header[4:8], "little"), int.from_bytes(header[8:12], "little")
    if magic != b"glTF" or version != 2 or declared_size != size:
        raise ValueError(f"invalid GLB v2 header or declared length: {path}")


def valid_blend(path: Path) -> None:
    import_sources.validate_source(path)
    with path.open("rb") as stream:
        prefix = stream.read(64)
    if prefix.startswith(b"\x28\xb5\x2f\xfd"):
        prefix = prefix[12:] if prefix[12:19] == b"BLENDER" else b""
    elif prefix.startswith(b"\x1f\x8b"):
        try:
            prefix = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(prefix, 64)
        except zlib.error as error:
            raise ValueError(f"invalid gzip-compressed Blender header: {path}") from error
    if len(prefix) < 12 or prefix[:7] != b"BLENDER" or prefix[7:8] not in {b"_", b"-"} or prefix[8:9] not in {b"v", b"V"} or not prefix[9:12].isdigit():
        raise ValueError(f"invalid Blender file header: {path}")


def valid_mp4(path: Path) -> None:
    import_sources.validate_source(path)
    size = path.stat().st_size
    with path.open("rb") as stream:
        header = stream.read(16)
    if len(header) < 8 or header[4:8] != b"ftyp":
        raise ValueError(f"invalid MP4 file type box: {path}")
    if size < 16:
        raise ValueError(f"truncated MP4 file type box: {path}")
    box_size = int.from_bytes(header[:4], "big")
    if box_size == 1:
        box_size = int.from_bytes(header[8:16], "big") if len(header) >= 16 else 0
    minimum_box_size = 24 if int.from_bytes(header[:4], "big") == 1 else 16
    if box_size != 0 and (box_size < minimum_box_size or box_size > size):
        raise ValueError(f"invalid MP4 file type box length: {path}")

def is_tracked(root: Path, relative: str) -> bool:
    result = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", relative],
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def record_revisions(root: Path, named_paths: list[str]) -> None:
    if not named_paths:
        raise ValueError("name at least one edited asset path")
    manifest_path = safe_file(root, "manifests/sources.json")
    try:
        records = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid sources manifest: {error}") from error
    if not isinstance(records, list):
        raise ValueError("sources manifest must be a JSON array")
    by_path: dict[str, dict[str, object]] = {}
    for row in records:
        if not isinstance(row, dict) or not isinstance(row.get("path"), str):
            raise ValueError("invalid sources manifest entry")
        clean = import_sources.safe_manifest_path(row["path"])
        source = import_sources.safe_manifest_path(row.get("source"))
        if not clean.startswith("characters/") or not source.startswith("tmp/3d/"):
            raise ValueError(f"invalid current source provenance: {source} -> {clean}")
        if clean in by_path:
            raise ValueError(f"duplicate manifest asset path: {clean}")
        by_path[clean] = row

    selected: list[tuple[str, Path, dict[str, object]]] = []
    seen: set[str] = set()
    for supplied in named_paths:
        relative = import_sources.safe_manifest_path(supplied)
        if relative in seen:
            raise ValueError(f"duplicate named path: {relative}")
        seen.add(relative)
        path_parts = PurePosixPath(relative).parts
        is_character_asset = len(path_parts) >= 3 and path_parts[0] == "characters" and path_parts[1] in {"races", "commander"}
        suffix = PurePosixPath(relative).suffix.lower()
        if not is_character_asset or (suffix == ".glb" and path_parts[-1] not in GLB_NAMES) or suffix not in {".glb", ".blend", ".mp4", ".png", ".jpg", ".jpeg", ".webp"}:
            raise ValueError(f"unsupported stable character media asset: {relative}")
        row = by_path.get(relative)
        if row is None:
            raise ValueError(f"asset is not listed in sources manifest: {relative}")
        path = safe_file(root, relative)
        if not is_tracked(root, relative):
            raise ValueError(f"asset is not tracked by git: {relative}")
        if suffix == ".glb":
            valid_glb(path)
        elif suffix == ".blend":
            valid_blend(path)
        elif suffix == ".mp4":
            valid_mp4(path)
        else:
            import_sources.validate_source(path)
        selected.append((relative, path, row))

    for relative, path, row in selected:
        row["bytes"] = path.stat().st_size
        row["sha256"] = import_sources.sha256(path)
    payload = (json.dumps(records, indent=2, sort_keys=True) + "\n").encode("utf-8")
    atomic_replace(manifest_path, payload)
    print(f"Recorded {len(selected)} stable asset revision(s); source provenance retained")


def atomic_replace(destination: Path, payload: bytes) -> None:
    fd, temporary_name = tempfile.mkstemp(prefix=".sources-", dir=destination.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if destination.is_symlink() or not stat.S_ISREG(destination.lstat().st_mode):
            raise ValueError(f"manifest is no longer a regular file: {destination}")
        os.replace(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(root: Path, relative: str, description: str) -> object:
    path = safe_file(root, relative)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {description}: {error}") from error


def verify_revision_entries(root: Path, revisions: object, description: str, *, require_bytes: bool = False) -> tuple[int, dict[str, tuple[str, int, str]]]:
    if not isinstance(revisions, list):
        raise ValueError(f"{description} manifest must be a JSON array")
    total = 0
    latest: dict[str, tuple[str, int, str]] = {}
    seen: set[tuple[str, str]] = set()
    for revision in revisions:
        if not isinstance(revision, dict) or not {"commit", "entries"}.issubset(revision):
            raise ValueError(f"{description} revisions require commit and entries")
        commit, entries = revision["commit"], revision["entries"]
        if not isinstance(commit, str) or not COMMIT_RE.fullmatch(commit):
            raise ValueError(f"invalid {description} commit: {commit!r}")
        if not isinstance(entries, list):
            raise ValueError(f"{description} entries must be a list for {commit}")
        for entry in entries:
            if not isinstance(entry, dict) or not {"source", "path", "sha256"}.issubset(entry):
                raise ValueError(f"invalid {description} entry for {commit}")
            relative = import_sources.safe_manifest_path(entry["path"])
            source = import_sources.safe_manifest_path(entry["source"])
            if not relative.startswith("characters/") or (description == "media history" and not source.startswith("tmp/3d/")):
                raise ValueError(f"invalid {description} source provenance: {source} -> {relative}")
            digest = entry["sha256"]
            if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
                raise ValueError(f"invalid historical SHA-256 for {relative}")
            key = commit, relative
            if key in seen:
                raise ValueError(f"duplicate historical path: {commit}:{relative}")
            seen.add(key)
            result = subprocess.run(["git", "show", f"{commit}:{relative}"], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            if result.returncode:
                detail = result.stderr.decode(errors="replace").strip()
                raise ValueError(f"cannot read historical blob {commit}:{relative}: {detail}")
            data = result.stdout
            if len(data) >= import_sources.MAX_BYTES:
                raise ValueError(f"historical file exceeds 100 MiB: {commit}:{relative}")
            if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError(f"historical blob is a Git LFS pointer: {commit}:{relative}")
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"historical hash mismatch: {commit}:{relative}")
            if require_bytes and (not isinstance(entry.get("bytes"), int) or isinstance(entry["bytes"], bool)):
                raise ValueError(f"invalid historical byte count for {relative}")
            if "bytes" in entry and entry["bytes"] != len(data):
                raise ValueError(f"historical byte count mismatch: {commit}:{relative}")
            latest[relative] = (digest, len(data), source)
            total += 1
    return total, latest


def verify_history(root: Path) -> None:
    old_total, _ = verify_revision_entries(root, read_json(root, "manifests/history.json", "history manifest"), "history")
    if old_total != HISTORY_COUNT:
        raise ValueError(f"expected {HISTORY_COUNT} historical paths, found {old_total}")
    media_history = read_json(root, "manifests/media-history.json", "media history manifest")
    media_total, latest = verify_revision_entries(root, media_history, "media history", require_bytes=True)
    artifacts = read_json(root, "manifests/artifacts.json", "artifacts manifest")
    if not isinstance(artifacts, dict) or not isinstance(artifacts.get("groups"), dict):
        raise ValueError("artifacts manifest must contain groups")
    archived_hashes: set[str] = set()
    for group in artifacts["groups"].values():
        if not isinstance(group, dict) or not isinstance(group.get("assets"), list):
            raise ValueError("artifact groups must contain asset lists")
        for asset in group["assets"]:
            if not isinstance(asset, dict) or not isinstance(asset.get("sha256"), str) or not isinstance(asset.get("size"), int):
                raise ValueError("invalid archived artifact entry")
            if 0 <= asset["size"] < import_sources.MAX_BYTES:
                archived_hashes.add(asset["sha256"])
    recorded_hashes = {entry["sha256"] for revision in media_history for entry in revision["entries"]}
    missing_hashes = archived_hashes - recorded_hashes
    if missing_hashes:
        raise ValueError(f"media history coverage missing {len(missing_hashes)} archived hash(es)")
    sources = read_json(root, "manifests/sources.json", "sources manifest")
    if not isinstance(sources, list):
        raise ValueError("sources manifest must be a JSON array")
    current: dict[str, tuple[str, int]] = {}
    for entry in sources:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not isinstance(entry.get("source"), str):
            raise ValueError("invalid current sources entry")
        digest, size = entry.get("sha256"), entry.get("bytes")
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest) or not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError("invalid current sources metadata")
        relative = import_sources.safe_manifest_path(entry["path"])
        source = import_sources.safe_manifest_path(entry["source"])
        if not relative.startswith("characters/") or not source.startswith("tmp/3d/"):
            raise ValueError(f"invalid current source provenance: {source} -> {relative}")
        if relative in current:
            raise ValueError(f"duplicate current source path: {relative}")
        safe_file(root, relative)
        current[relative] = source
    for relative, (_digest, _size, source) in latest.items():
        if current.get(relative) != source:
            raise ValueError(f"media history current path or provenance missing: {relative}")
    print(f"Verified {old_total} historical paths and {media_total} media revisions offline")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", help="repository root (defaults to this model repository)")
    parser.add_argument("--verify-history", action="store_true", help="verify historical blobs using local git objects only")
    parser.add_argument("paths", nargs="*", help="explicit tracked stable asset paths relative to the repository")
    args = parser.parse_args()
    if args.verify_history and args.paths:
        parser.error("--verify-history cannot be combined with asset paths")
    if not args.verify_history and not args.paths:
        parser.error("provide one or more asset paths, or use --verify-history")
    try:
        root = repo_root(args.repo)
        if args.verify_history:
            verify_history(root)
        else:
            record_revisions(root, args.paths)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
