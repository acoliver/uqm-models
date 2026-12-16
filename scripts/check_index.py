#!/usr/bin/env python3
"""Reject blobs that cannot safely live in the ordinary GitHub repository."""
from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

MAX_BLOB_SIZE = 100 * 1024 * 1024
WEIGHT_SUFFIXES = {
    ".safetensors",
    ".gguf",
    ".ckpt",
    ".pth",
    ".pt",
    ".onnx",
    ".engine",
}
CACHE_PARTS = {
    ".cache",
    ".huggingface",
    "cache",
    "caches",
    "huggingface",
    "model_cache",
    "transformers_cache",
}
LFS_HEADER = b"version https://git-lfs.github.com/spec/v1"
CHARACTER_BINARY_SUFFIXES = {".blend", ".glb", ".mp4"}
REVISIONED_BINARY_NAME = re.compile(r".+[-_.](?:v)?\d+$", re.IGNORECASE)
VERSIONED_DIRECTORY = re.compile(r"v\d+", re.IGNORECASE)


def git(repo: Path, *args: str, input: bytes | None = None) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        input=input,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        message = result.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(message or f"git {' '.join(args)} failed")
    return result.stdout


def forbidden_path(path: str) -> str | None:
    posix_path = PurePosixPath(path)
    parts = {part.lower() for part in posix_path.parts}
    name = posix_path.name.lower()
    suffix = Path(name).suffix
    if parts & CACHE_PARTS:
        return "model weight/cache file"
    if suffix in WEIGHT_SUFFIXES or (
        "weight" in name and suffix in {".bin", ".model"}
    ):
        return "model weight/cache file"
    if posix_path.parts and posix_path.parts[0].lower() == "characters":
        versioned_directory = any(
            VERSIONED_DIRECTORY.fullmatch(part) for part in posix_path.parts[1:-1]
        )
        revisioned_binary = (
            suffix in CHARACTER_BINARY_SUFFIXES
            and REVISIONED_BINARY_NAME.fullmatch(posix_path.stem)
        )
        if versioned_directory or revisioned_binary:
            return "use stable binary filenames and directory names; numbered revisions are rejected"
    return None


def staged_entries(repo: Path) -> list[tuple[str, str]]:
    entries = git(repo, "ls-files", "--stage", "-z").split(b"\0")
    result = []
    for entry in entries:
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, oid, stage = metadata.decode("ascii").split()
        if mode != "160000":
            result.append((raw_path.decode("utf-8", "surrogateescape"), oid))
    return result


def reachable_entries(repo: Path) -> list[tuple[str, str]]:
    result = []
    for record in git(repo, "rev-list", "--objects", "--all").splitlines():
        oid, _, path = record.partition(b" ")
        if path:
            result.append((path.decode("utf-8", "surrogateescape"), oid.decode("ascii")))
    return result


def blob_size(repo: Path, oid: str) -> int | None:
    info = git(repo, "cat-file", "--batch-check=%(objecttype) %(objectsize)", input=(oid + "\n").encode())
    object_type, size = info.decode("ascii").strip().split()
    if object_type != "blob":
        return None
    return int(size)


def is_lfs_pointer(repo: Path, oid: str, size: int) -> bool:
    if size > 1024:
        return False
    content = git(repo, "cat-file", "blob", oid)
    return content.startswith(LFS_HEADER + b"\n")


def check_index(repo: Path, include_all: bool = False) -> list[str]:
    issues = []
    seen = set()
    entries = staged_entries(repo)
    if include_all:
        # Include every local ref so a clone is checked for already-tracked blobs too.
        entries += reachable_entries(repo)
    for path, oid in entries:
        issue = forbidden_path(path)
        if issue:
            issues.append(f"{path}: {issue}")
        if oid in seen:
            continue
        seen.add(oid)
        size = blob_size(repo, oid)
        if size is None:
            continue
        if size >= MAX_BLOB_SIZE:
            issues.append(f"{path}: blob is {size} bytes; GitHub's 100 MiB limit is exclusive")
        if is_lfs_pointer(repo, oid, size):
            issues.append(f"{path}: Git LFS pointer detected; this repository does not use LFS")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="repository to inspect (defaults to cwd)")
    parser.add_argument(
        "--all",
        action="store_true",
        help="also inspect blobs reachable from every local ref",
    )
    args = parser.parse_args()
    try:
        issues = check_index(args.repo.resolve(), include_all=args.all)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"index safety check failed: {exc}", file=sys.stderr)
        return 2
    if issues:
        print("Repository safety check rejected these entries:")
        for issue in issues:
            print(f"  - {issue}")
        return 1
    print("Repository safety check passed (staged index and all reachable refs).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
