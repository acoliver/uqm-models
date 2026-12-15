#!/usr/bin/env python3
"""Record deliberate edits to stable GLB paths and verify reconstructed history."""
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
        raise ValueError("name at least one edited GLB path")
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
        if len(path_parts) < 4 or path_parts[:2] != ("characters", "races") or path_parts[-1] not in GLB_NAMES:
            raise ValueError(f"only stable characters/races/**/model.glb or props.glb are accepted: {relative}")
        row = by_path.get(relative)
        if row is None:
            raise ValueError(f"asset is not listed in sources manifest: {relative}")
        path = safe_file(root, relative)
        if not is_tracked(root, relative):
            raise ValueError(f"asset is not tracked by git: {relative}")
        valid_glb(path)
        selected.append((relative, path, row))

    for relative, path, row in selected:
        row["bytes"] = path.stat().st_size
        row["sha256"] = import_sources.sha256(path)
    payload = (json.dumps(records, indent=2, sort_keys=True) + "\n").encode("utf-8")
    atomic_replace(manifest_path, payload)
    print(f"Recorded {len(selected)} stable GLB revision(s); source provenance retained")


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


def verify_history(root: Path) -> None:
    history_path = safe_file(root, "manifests/history.json")
    try:
        history = json.loads(history_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid history manifest: {error}") from error
    if not isinstance(history, list):
        raise ValueError("history manifest must be a JSON array")
    total = 0
    seen: set[tuple[str, str]] = set()
    for revision in history:
        if not isinstance(revision, dict) or set(revision) != {"commit", "entries"}:
            raise ValueError("history revisions must contain commit and entries")
        commit = revision["commit"]
        entries = revision["entries"]
        if not isinstance(commit, str) or not COMMIT_RE.fullmatch(commit):
            raise ValueError(f"invalid historical commit: {commit!r}")
        if not isinstance(entries, list):
            raise ValueError(f"history entries must be a list for {commit}")
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"source", "path", "sha256"}:
                raise ValueError(f"invalid history entry for {commit}")
            relative = import_sources.safe_manifest_path(entry["path"])
            import_sources.safe_manifest_path(entry["source"])
            digest = entry["sha256"]
            if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
                raise ValueError(f"invalid historical SHA-256 for {relative}")
            key = (commit, relative)
            if key in seen:
                raise ValueError(f"duplicate historical path: {commit}:{relative}")
            seen.add(key)
            result = subprocess.run(
                ["git", "show", f"{commit}:{relative}"],
                cwd=root,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if result.returncode:
                raise ValueError(f"cannot read historical blob {commit}:{relative}: {result.stderr.decode(errors='replace').strip()}")
            data = result.stdout
            if len(data) >= import_sources.MAX_BYTES:
                raise ValueError(f"historical file exceeds 100 MiB: {commit}:{relative}")
            if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError(f"historical blob is a Git LFS pointer: {commit}:{relative}")
            actual = hashlib.sha256(data).hexdigest()
            if actual != digest:
                raise ValueError(f"historical hash mismatch: {commit}:{relative}")
            total += 1
    if total != HISTORY_COUNT:
        raise ValueError(f"expected {HISTORY_COUNT} historical paths, found {total}")
    print(f"Verified {total} historical paths offline")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", help="repository root (defaults to this model repository)")
    parser.add_argument("--verify-history", action="store_true", help="verify historical blobs using local git objects only")
    parser.add_argument("paths", nargs="*", help="explicit tracked stable GLB paths relative to the repository")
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
