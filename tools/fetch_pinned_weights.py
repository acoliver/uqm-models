#!/usr/bin/env python3
"""Fetch only explicitly pinned Hugging Face files and verify them before install."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_blob_id_file(path: Path) -> str:
    size = path.stat().st_size
    digest = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relative_path(value: str) -> Path:
    candidate = PurePosixPath(value)
    if candidate.is_absolute() or not candidate.parts or any(part in ("", ".", "..") for part in candidate.parts):
        raise ValueError(f"unsafe artifact path: {value!r}")
    return Path(*candidate.parts)


def fetch_one(base_url: str, artifact: dict, destination: Path) -> Path:
    rel = safe_relative_path(artifact["path"])
    expected_size = int(artifact["size"])
    expected_sha = artifact.get("sha256")
    expected_blob = artifact.get("git_blob_id")
    if expected_sha is not None:
        expected_sha = expected_sha.lower()
        if len(expected_sha) != 64 or any(ch not in "0123456789abcdef" for ch in expected_sha):
            raise ValueError(f"invalid SHA-256 for {rel}")
    if expected_blob is not None:
        expected_blob = expected_blob.lower()
        if len(expected_blob) != 40 or any(ch not in "0123456789abcdef" for ch in expected_blob):
            raise ValueError(f"invalid Git blob ID for {rel}")
    target = destination / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        matches = target.stat().st_size == expected_size
        if expected_sha is not None:
            matches = matches and sha256_file(target) == expected_sha
        if expected_blob is not None:
            matches = matches and git_blob_id_file(target) == expected_blob
        if matches:
            return target
        raise ValueError(f"existing file does not match pinned artifact: {target}")

    url = f"{base_url.rstrip('/')}/{rel.as_posix()}"
    if urlsplit(url).scheme in ("http", "https"):
        url += "?download=true"
    request = Request(url, headers={"User-Agent": "uqm-models-pinned-fetch/1"})
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as output, urlopen(request, timeout=60) as response:
            total = 0
            digest = hashlib.sha256()
            blob_digest = hashlib.sha1(f"blob {expected_size}\0".encode())
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                total += len(block)
                if total > expected_size:
                    raise ValueError(f"download exceeds pinned size for {rel}")
                digest.update(block)
                blob_digest.update(block)
                output.write(block)
        actual_sha = digest.hexdigest()
        actual_blob = blob_digest.hexdigest()
        if total != expected_size or (expected_sha is not None and actual_sha != expected_sha) or (expected_blob is not None and actual_blob != expected_blob):
            raise ValueError(f"download integrity failure for {rel}: {total} bytes, sha256={actual_sha}, git_blob_id={actual_blob}")
        os.replace(temp, target)
        return target
    finally:
        temp.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--repo", help="repository key from manifest; defaults to its only repository")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    repos = manifest["repositories"]
    if args.repo is None:
        if len(repos) != 1:
            parser.error("--repo is required when the manifest contains multiple repositories")
        args.repo = next(iter(repos))
    if args.repo not in repos:
        parser.error(f"unknown repository: {args.repo}")
    repo = repos[args.repo]
    revision = repo["revision"]
    base = f"https://huggingface.co/{repo['id']}/resolve/{revision}"
    for artifact in repo["files"]:
        print(fetch_one(base, artifact, args.destination))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
