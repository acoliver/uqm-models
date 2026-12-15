#!/usr/bin/env python3
"""Build, verify, and safely restore the UQM model asset release bundles."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests" / "artifacts.json"
DIST = ROOT / "dist" / "v0.1.0"
MAX_ASSET_SIZE = 2 * 1024**3
CHUNK_SIZE = 1024 * 1024


class ArtifactError(Exception):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_relative(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or "\\" in value or any(part in ("", ".", "..") for part in path.parts):
        raise ArtifactError(f"unsafe archive path: {value!r}")
    return path


def load_manifest() -> dict:
    try:
        document = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactError(f"cannot read manifest: {error}") from error
    if document.get("version") != 1 or not document.get("groups"):
        raise ArtifactError("unsupported or empty artifact manifest")
    return document


def build(source_root: Path, output: Path) -> None:
    document = load_manifest()
    source_root = source_root.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=True)
    generated_groups = {}
    archive_hashes = []
    for group_name, group in sorted(document["groups"].items()):
        paths = sorted(set(group["paths"]))
        seen = {}
        entries = []
        for source_rel in paths:
            rel = safe_relative(source_rel)
            source = source_root.joinpath(*rel.parts)
            if source.is_symlink() or not source.is_file():
                raise ArtifactError(f"missing or non-regular source asset: {source}")
            resolved = source.resolve(strict=True)
            if source_root not in resolved.parents:
                raise ArtifactError(f"source escapes source root: {source}")
            size = source.stat().st_size
            if size >= MAX_ASSET_SIZE:
                raise ArtifactError(f"asset must be smaller than 2 GiB: {source} ({size} bytes)")
            digest = sha256_file(source)
            member = seen.setdefault(digest, f"tmp/3d/{rel.as_posix()}")
            entries.append({
                "source_path": rel.as_posix(),
                "archive_path": member,
                "size": size,
                "sha256": digest,
            })
        archive_name = group["archive"]
        archive_path = output / archive_name
        members = {entry["archive_path"]: entry for entry in entries}
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=6, allowZip64=False) as archive:
            for member, item in sorted(members.items()):
                source = source_root / item["source_path"]
                info = zipfile.ZipInfo(member, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                with source.open("rb") as source_stream, archive.open(info, "w") as target_stream:
                    shutil.copyfileobj(source_stream, target_stream, CHUNK_SIZE)
        archive_digest = sha256_file(archive_path)
        generated_groups[group_name] = {
            "archive": archive_name,
            "sha256": archive_digest,
            "paths": paths,
            "unique_assets": len(members),
            "source_paths": len(entries),
            "assets": entries,
        }
        archive_hashes.append((archive_digest, archive_name))
    document["groups"] = generated_groups
    document.pop("source_root", None)
    MANIFEST.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sums_path = output / "SHA256SUMS"
    sums_path.write_text("".join(f"{digest}  {name}\n" for digest, name in sorted(archive_hashes)), encoding="ascii")
    print(f"Built {len(archive_hashes)} archives in {output}")


def parse_sums(path: Path) -> dict[str, str]:
    try:
        lines = path.read_text(encoding="ascii").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise ArtifactError(f"cannot read SHA256SUMS: {error}") from error
    result = {}
    for line in lines:
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64 or parts[1] in result:
            raise ArtifactError("malformed SHA256SUMS")
        safe_relative(parts[1])
        result[parts[1]] = parts[0]
    return result


def inspect_bundle(bundle: Path) -> tuple[dict, dict[str, str]]:
    document = load_manifest()
    sums = parse_sums(bundle / "SHA256SUMS")
    expected = {group["archive"] for group in document["groups"].values()}
    if set(sums) != expected:
        raise ArtifactError("SHA256SUMS archive list does not match manifest")
    for group in document["groups"].values():
        name = group["archive"]
        committed_digest = group.get("sha256")
        if not isinstance(committed_digest, str) or len(committed_digest) != 64:
            raise ArtifactError(f"missing committed archive checksum: {name}")
        archive_path = bundle / safe_relative(name)
        if archive_path.is_symlink() or not archive_path.is_file():
            raise ArtifactError(f"archive checksum mismatch: {name}")
        actual_digest = sha256_file(archive_path)
        if actual_digest != committed_digest:
            raise ArtifactError(f"committed archive checksum mismatch: {name}")
        if actual_digest != sums[name]:
            raise ArtifactError(f"archive checksum mismatch: {name}")
    for group in document["groups"].values():
        archive_path = bundle / group["archive"]
        by_member = {}
        for asset in group["assets"]:
            safe_relative(asset["source_path"])
            member = safe_relative(asset["archive_path"]).as_posix()
            if not member.startswith("tmp/3d/"):
                raise ArtifactError(f"manifest archive path mismatch: {member}")
            previous = by_member.setdefault(member, asset)
            if (previous["size"], previous["sha256"]) != (asset["size"], asset["sha256"]):
                raise ArtifactError(f"conflicting deduplicated asset metadata: {member}")
        try:
            with zipfile.ZipFile(archive_path) as archive:
                infos = archive.infolist()
                names = [info.filename for info in infos]
                if len(names) != len(set(names)) or set(names) != set(by_member):
                    raise ArtifactError(f"archive entries do not match manifest: {group['archive']}")
                for info in infos:
                    safe_relative(info.filename)
                    mode = info.external_attr >> 16
                    if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
                        raise ArtifactError(f"non-regular archive entry: {info.filename}")
                    asset = by_member[info.filename]
                    if info.file_size != asset["size"] or info.file_size >= MAX_ASSET_SIZE:
                        raise ArtifactError(f"archive size mismatch: {info.filename}")
                    digest = hashlib.sha256()
                    with archive.open(info) as stream:
                        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
                            digest.update(chunk)
                    if digest.hexdigest() != asset["sha256"]:
                        raise ArtifactError(f"asset checksum mismatch: {info.filename}")
                bad_member = archive.testzip()
                if bad_member:
                    raise ArtifactError(f"corrupt ZIP member: {bad_member}")
        except (OSError, zipfile.BadZipFile, RuntimeError) as error:
            raise ArtifactError(f"invalid archive {group['archive']}: {error}") from error
    return document, sums


def restore(bundle: Path, destination: Path) -> int:
    document, _ = inspect_bundle(bundle)
    destination = destination.absolute()
    for ancestor in (destination, *destination.parents):
        if ancestor.is_symlink():
            raise ArtifactError(f"symlink in restore destination: {ancestor}")
    if destination.exists() and not destination.is_dir():
        raise ArtifactError(f"restore destination must be a real directory: {destination}")
    files = []
    seen = set()
    for group in document["groups"].values():
        for asset in group["assets"]:
            target_rel = safe_relative(f"tmp/3d/{asset['source_path']}").as_posix()
            if target_rel in seen:
                continue
            seen.add(target_rel)
            files.append((group["archive"], asset, target_rel))
    for _, _, rel in files:
        target = destination.joinpath(*PurePosixPath(rel).parts)
        parent = target.parent
        cursor = destination
        for part in PurePosixPath(rel).parts[:-1]:
            cursor = cursor / part
            if cursor.is_symlink():
                raise ArtifactError(f"symlink in restore path: {cursor}")
        if target.exists() or target.is_symlink():
            raise ArtifactError(f"refusing to overwrite existing path: {target}")
    destination.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for archive_name, asset, rel in files:
            target = destination.joinpath(*PurePosixPath(rel).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            created.append(target)
            digest = hashlib.sha256()
            size = 0
            try:
                with os.fdopen(descriptor, "wb") as output:
                    with zipfile.ZipFile(bundle / archive_name) as archive, archive.open(asset["archive_path"]) as source:
                        for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
                            output.write(chunk)
                            digest.update(chunk)
                            size += len(chunk)
            except Exception:
                target.unlink(missing_ok=True)
                created.remove(target)
                raise
            if size != asset["size"] or digest.hexdigest() != asset["sha256"]:
                raise ArtifactError(f"restored checksum mismatch: {rel}")
    except Exception:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
    return len(files)


def download(release: str, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["GH_PROMPT_DISABLED"] = "1"
    try:
        subprocess.run(["gh", "release", "download", release, "--repo", "acoliver/uqm-models",
                        "--dir", str(destination)], check=True, env=env)
    except FileNotFoundError as error:
        raise ArtifactError("GitHub CLI 'gh' is required for release downloads") from error
    except subprocess.CalledProcessError as error:
        raise ArtifactError(f"gh release download failed (exit {error.returncode})") from error
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build", help="build deterministic release ZIP files")
    build_parser.add_argument("--source-root", type=Path, default=Path("tmp/3d"))
    build_parser.add_argument("--output", type=Path, default=DIST)
    verify_parser = subparsers.add_parser("verify", help="validate archive and asset checksums")
    verify_parser.add_argument("--bundle", type=Path, default=DIST)
    restore_parser = subparsers.add_parser("restore", help="restore verified assets without overwriting files")
    restore_parser.add_argument("--bundle", type=Path, default=DIST)
    restore_parser.add_argument("--destination", type=Path, default=ROOT / "restored")
    restore_parser.add_argument("--release", help="download this GitHub release with gh before restoring")
    args = parser.parse_args()
    try:
        if args.command == "build":
            build(args.source_root, args.output)
        elif args.command == "verify":
            document, _ = inspect_bundle(args.bundle)
            print(f"Verified {sum(g['unique_assets'] for g in document['groups'].values())} unique assets")
        else:
            bundle = download(args.release, args.bundle) if args.release else args.bundle
            print(f"Restored {restore(bundle, args.destination)} files to {args.destination}")
    except (ArtifactError, OSError, zipfile.BadZipFile) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
