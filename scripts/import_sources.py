#!/usr/bin/env python3
"""Safely import the allowlisted UQM source assets into this ordinary-Git tree."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile

M = Path(__file__).resolve().parents[1]
DEFAULT_CORE_ROOT = M.parents[1]
MAX_BYTES = 100 * 1024 * 1024


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def has_symlink_component(path: Path, root: Path) -> bool:
    current = root
    for part in path.relative_to(root).parts:
        current /= part
        if current.is_symlink():
            return True
    return False


def validate_source(path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"source is not a regular non-symlink file: {path}")
    size = path.stat().st_size
    if size >= MAX_BYTES:
        raise ValueError(f"source exceeds 100 MiB: {path} ({size} bytes)")
    with path.open("rb") as stream:
        prefix = stream.read(200)
    if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise ValueError(f"Git LFS pointer is not an asset: {path}")


def source_records() -> list[dict[str, object]]:
    manifest = M / "manifests/sources.json"
    if has_symlink_component(manifest, M) or not manifest.is_file():
        raise FileNotFoundError(f"missing or unsafe current sources manifest: {manifest}")
    records = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("sources manifest must be a non-empty JSON array")
    seen: set[str] = set()
    for row in records:
        if not isinstance(row, dict) or not {"path", "source", "bytes", "sha256"}.issubset(row):
            raise ValueError("sources manifest entries require path, source, bytes, and sha256")
        destination = safe_manifest_path(row["path"])
        source = safe_manifest_path(row["source"])
        if not destination.startswith("characters/") or not source.startswith("tmp/3d/"):
            raise ValueError(f"manifest paths must map tmp/3d sources into characters: {source} -> {destination}")
        if destination in seen:
            raise ValueError(f"duplicate manifest destination: {destination}")
        seen.add(destination)
    return records


def import_assets(core_root: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    root = M.resolve()
    core_root = core_root.resolve()
    for row in source_records():
        destination = str(row["path"])
        source_relative = str(row["source"])
        source = core_root / source_relative
        if has_symlink_component(source, core_root):
            raise ValueError(f"source path contains a symlink: {source}")
        validate_source(source)
        if source.stat().st_size != row["bytes"] or sha256(source) != row["sha256"]:
            raise ValueError(f"original source differs from current manifest: {source}")
        target = M / destination
        if has_symlink_component(target, M):
            raise ValueError(f"destination contains a symlink: {destination}")
        if not target.resolve(strict=False).is_relative_to(root):
            raise ValueError(f"destination escapes target: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            raise ValueError(f"refusing destination symlink: {target}")
        src_hash = sha256(source)
        if target.exists():
            validate_source(target)
            if target.stat().st_size != source.stat().st_size or sha256(target) != src_hash:
                raise FileExistsError(f"refusing to overwrite different material: {target}")
        else:
            fd, temporary_name = tempfile.mkstemp(prefix=".import-", dir=target.parent)
            temporary = Path(temporary_name)
            try:
                with os.fdopen(fd, "wb") as out, source.open("rb") as inp:
                    shutil.copyfileobj(inp, out, 1024 * 1024)
                    out.flush()
                    os.fsync(out.fileno())
                if temporary.stat().st_size != source.stat().st_size or sha256(temporary) != src_hash:
                    raise OSError(f"copy verification failed: {source}")
                try:
                    os.link(temporary, target)
                except FileExistsError:
                    if target.is_symlink() or target.stat().st_size != source.stat().st_size or sha256(target) != src_hash:
                        raise FileExistsError(f"racing destination differs: {target}")
                temporary.unlink()
            finally:
                if temporary.exists():
                    temporary.unlink()
        records.append({
            "path": destination,
            "source": source_relative,
            "bytes": source.stat().st_size,
            "sha256": src_hash,
        })
    return records


def write_manifest(records: list[dict[str, object]]) -> None:
    manifest = M / "manifests/sources.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(records, indent=2, sort_keys=True) + "\n").encode()
    if manifest.is_symlink():
        raise ValueError(f"refusing manifest symlink: {manifest}")
    if manifest.exists():
        existing = json.loads(manifest.read_text())
        current = {str(row["path"]): row for row in records}
        if not isinstance(existing, list):
            raise ValueError(f"unexpected manifest format: {manifest}")
        for row in existing:
            if not isinstance(row, dict) or row.get("path") not in current or row != current[row["path"]]:
                raise FileExistsError(f"refusing to replace unrelated manifest material: {manifest}")
        if manifest.read_bytes() == payload:
            return
    fd, temporary_name = tempfile.mkstemp(prefix=".sources-", dir=manifest.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if manifest.exists():
            if manifest.is_symlink():
                raise ValueError(f"refusing manifest symlink: {manifest}")
            os.replace(temporary, manifest)
        else:
            try:
                os.link(temporary, manifest)
            except FileExistsError:
                if manifest.is_symlink() or manifest.read_bytes() != payload:
                    raise FileExistsError(f"racing manifest differs: {manifest}")
    finally:
        temporary.unlink(missing_ok=True)


def safe_manifest_path(value: object) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"invalid manifest path: {value!r}")
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts) or path.as_posix() != value:
        raise ValueError(f"unsafe manifest path: {value!r}")
    return path.as_posix()


def verify_offline() -> None:
    manifest = M / "manifests/sources.json"
    if has_symlink_component(manifest, M) or not manifest.is_file():
        raise FileNotFoundError(f"missing or unsafe manifest: {manifest}")
    records = json.loads(manifest.read_text())
    if not isinstance(records, list) or not records:
        raise ValueError("manifest must be a non-empty JSON array")
    expected: set[str] = set()
    total = 0
    for row in records:
        if not isinstance(row, dict) or set(row) != {"path", "source", "bytes", "sha256"}:
            raise ValueError("manifest entries must contain exactly path, source, bytes, and sha256")
        relative = safe_manifest_path(row["path"])
        source = safe_manifest_path(row["source"])
        if not relative.startswith("characters/") or not source.startswith("tmp/3d/"):
            raise ValueError(f"manifest paths must map tmp/3d sources into characters: {source} -> {relative}")
        if relative in expected:
            raise ValueError(f"duplicate manifest destination: {relative}")
        expected.add(relative)
        digest = row["sha256"]
        size = row["bytes"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"invalid SHA-256 for {relative}")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0 or size >= MAX_BYTES:
            raise ValueError(f"invalid byte count for {relative}")
        target = M / relative
        if has_symlink_component(target, M):
            raise ValueError(f"destination contains a symlink: {relative}")
        if not target.resolve(strict=False).is_relative_to(M.resolve()):
            raise ValueError(f"destination escapes repository: {relative}")
        try:
            mode = target.lstat().st_mode
        except FileNotFoundError as error:
            raise FileNotFoundError(f"missing imported asset: {relative}") from error
        if not stat.S_ISREG(mode):
            raise ValueError(f"imported asset is not a regular non-symlink file: {relative}")
        validate_source(target)
        if target.stat().st_size != size or sha256(target) != digest:
            raise ValueError(f"imported asset is corrupt: {relative}")
        total += size
    actual: set[str] = set()
    characters = M / "characters"
    if characters.exists():
        for path in characters.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"unsafe symlink in character asset tree: {path.relative_to(M).as_posix()}")
            if path.is_file():
                actual.add(path.relative_to(M).as_posix())
    extras = actual - expected
    if extras:
        raise ValueError(f"unmanifested imported assets: {', '.join(sorted(extras))}")
    missing = expected - actual
    if missing:
        raise ValueError(f"missing imported assets: {', '.join(sorted(missing))}")
    print(f"Verified {len(records)} manifest entries offline, {total:,} bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify imports against original sources")
    parser.add_argument("--verify", action="store_true", help="verify manifest and assets offline")
    parser.add_argument("--core-root", type=Path, default=DEFAULT_CORE_ROOT, help="UQM checkout root containing tmp/3d")
    args = parser.parse_args()
    if args.check and args.verify:
        parser.error("--check and --verify are mutually exclusive")
    manifest = M / "manifests/sources.json"
    if args.verify:
        verify_offline()
        return
    if args.check:
        records: list[dict[str, object]] = []
        core_root = args.core_root.resolve()
        for row in source_records():
            destination = str(row["path"])
            source = core_root / str(row["source"])
            if has_symlink_component(source, core_root):
                raise ValueError(f"source path contains a symlink: {source}")
            validate_source(source)
            target = M / destination
            if has_symlink_component(target, M):
                raise ValueError(f"destination contains a symlink: {destination}")
            if target.is_symlink() or not target.is_file():
                raise FileNotFoundError(f"missing or unsafe imported asset: {target}")
            source_hash = sha256(source)
            if target.stat().st_size != source.stat().st_size or sha256(target) != source_hash:
                raise ValueError(f"imported asset differs from its source: {target}")
            records.append({
                "path": destination,
                "source": str(row["source"]),
                "bytes": source.stat().st_size,
                "sha256": source_hash,
            })
        if not manifest.is_file() or manifest.is_symlink():
            raise FileNotFoundError(manifest)
        recorded = json.loads(manifest.read_text())
        if recorded != records:
            raise ValueError("manifest does not match the selected originals and imported assets")
        print(f"Verified {len(records)} imports, {sum(int(row['bytes']) for row in records):,} bytes")
    else:
        records = import_assets(args.core_root)
        write_manifest(records)
        print(f"Imported/verified {len(records)} files, {sum(int(row['bytes']) for row in records):,} bytes")


if __name__ == "__main__":
    main()
