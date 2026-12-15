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

# Canonical assets only. This excludes generated GLB intermediates, previews,
# frame captures, review artifacts and video.blend by construction.
RACE_NAMES = {
    "model.glb", "props.glb", "human.blend", "human.json", "concept.json",
    "line.json", "game_anims.json", "anim.json", "scene.json", "video.json",
    "turnaround_check.json", "turnaround.png", "turnaround_zoq.png",
    "turnaround_fot.png", "turnaround_pik.png", "sprite_4x.png",
    "game_regions.png", "hero.png", "hero_shirtless.png", "plate.png",
    "face_concept.png", "face_concept.json", "concept.png", "concept.jpg",
    "briefs.json", "CONCEPT_BRIEF.md",
}

# Curated originals and authored reference/configuration inputs from P. Paths
# remain relative to P beneath characters/commander/source/.
P_FILES = {
    "tailored_speech_01/Commander_Speaking.blend",
    "tailored_speech_01/NOTES.md",
    "hair_01/Commander_Hair.blend",
    "hair_01/append/Commander_Hair_Collection.blend",
    "hair_01/ref/concept_head.png",
    "hair_01/ref/hero_small.png",
    "arm_rest_sculpt_01/trials/t06.blend",
    "arm_rest_sculpt_01/ref/hero.png",
    "arm_rest_sculpt_01/ref/hero_shirtless.png",
    "arm_rest_sculpt_01/ref/tailored_f0161.png",
    "arm_volume_reference_01/NOTES.md",
    "arm_volume_reference_01/commander_arm_volume_reference.png",
    "face/HANDOFF.md",
    "face/head_contract.json",
    "face/compare_t6_originals.json",
    "body/concept.jpg",
    "body/concept_shirtless.jpg",
    "body/authored_shape.json",
    "body/pose_authorship.json",
    "body/buff_physical.json",
    "body/correction_physical.json",
    "body/final_physical.json",
    "body/seed_physical.json",
    "body/trial2_physical.json",
    "body/final_control_channels.json",
    "body/HEAD_ADAPTER.json",
    "body/adapter_final.json",
    "body/neutral_final_front.png",
    "body/neutral_final_side.png",
    "body/neutral_final_back.png",
    "body/neutral_final_quarter.png",
    "body/fold_final_front.png",
    "body/fold_final_side.png",
    "body/fold_final_back.png",
    "body/fold_final_quarter.png",
    "proportion_v1/concept_grid.jpg",
    "skin_v1/concept_chest_neck_crop.png",
    "skin_v2/concept_sampling_reference.jpg",
    "skin_v2/reference_epidermis_detail.png",
    "skin_v3/concept_safe.jpg",
}
RACE_EXTRA_FILES = {
    "commander/fit/hero_face.png",
    "commander/fit/ref_front.png",
    "commander/fit/ref_side.png",
    "commander/fit/ref_head_front.png",
    "commander/fit/ref_head_side.png",
    "commander/fit/ref.json",
    "commander/fit/concept_pose.json",
    "commander/fit/fit_ict.json",
    "commander/fit/face_skin_v5.png",
    "syreen/fit/head_sheet.png",
}
EARLY_RACE_FILES = {
    "urquan/model.glb": "tmp/3d/out2/urquan_mv_textured.glb",
    "urquan/concept.png": "tmp/3d/concept2/urquan_photoreal_hero.png",
    "urquan/turnaround.png": "tmp/3d/concept2/urquan_turnaround.png",
    "talkingpet/model.glb": "tmp/3d/pet/pet_textured.glb",
    "talkingpet/concept.png": "tmp/3d/pet/pet_photoreal_hero.png",
    "talkingpet/turnaround.png": "tmp/3d/pet/pet_turnaround.png",
}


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


def candidates(core_root: Path) -> list[tuple[Path, str]]:
    core_root = core_root.resolve()
    races = core_root / "tmp/3d/races"
    commander = core_root / "tmp/3d/scratch/commander_wrap/under_biceps_contract/work/commander_human_rebuild_20261111"
    selected: dict[str, Path] = {}
    if not races.is_dir():
        raise FileNotFoundError(races)
    for source in races.rglob("*"):
        rel = source.relative_to(races)
        if "_old" in rel.parts or source.is_symlink() or not source.is_file():
            continue
        if source.name not in RACE_NAMES:
            continue
        # Exclude incidental outputs and intermediate data even if names change.
        if any(part in {"logs", "frames", "renders", "reviews", "review", "__pycache__"} for part in rel.parts):
            continue
        selected[f"characters/races/{rel.as_posix()}"] = source
    for relative in sorted(RACE_EXTRA_FILES):
        source = races / relative
        if not source.is_file() or source.is_symlink():
            raise FileNotFoundError(f"allowlisted race reference missing or unsafe: {source}")
        selected[f"characters/races/{relative}"] = source
    for relative in sorted(P_FILES):
        source = commander / relative
        if not source.exists():
            raise FileNotFoundError(f"allowlisted source missing: {source}")
        if source.is_symlink():
            raise ValueError(f"allowlisted source is a symlink: {source}")
        destination = PurePosixPath("characters/commander/source") / relative
        selected[destination.as_posix()] = source
    for relative, source_relative in sorted(EARLY_RACE_FILES.items()):
        selected[f"characters/races/{relative}"] = core_root / source_relative
    for source in selected.values():
        if has_symlink_component(source, core_root):
            raise ValueError(f"source path contains a symlink: {source}")
    return [(source, destination) for destination, source in sorted(selected.items())]


def import_assets(core_root: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    root = M.resolve()
    for source, destination in candidates(core_root):
        validate_source(source)
        target = M / destination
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
            "source": source.relative_to(core_root.resolve()).as_posix(),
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
        safe_manifest_path(row["source"])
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
    for base in (M / "characters/races", M / "characters/commander/source"):
        if base.exists():
            for path in base.rglob("*"):
                if path.is_symlink():
                    raise ValueError(f"unsafe symlink in imported asset tree: {path.relative_to(M).as_posix()}")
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
        for source, destination in candidates(args.core_root):
            validate_source(source)
            target = M / destination
            if target.is_symlink() or not target.is_file():
                raise FileNotFoundError(f"missing or unsafe imported asset: {target}")
            source_hash = sha256(source)
            if target.stat().st_size != source.stat().st_size or sha256(target) != source_hash:
                raise ValueError(f"imported asset differs from its source: {target}")
            records.append({
                "path": destination,
                "source": source.relative_to(args.core_root.resolve()).as_posix(),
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
