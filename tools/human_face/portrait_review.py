"""Create private, anonymous five-view portrait review batches."""

from __future__ import annotations

import re
import secrets
from pathlib import Path
from statistics import median
from typing import Mapping

from PIL import Image, ImageDraw

FIVE_VIEWS = ("front", "turn", "profile", "rear", "pose")
_PROFILE_ROW = 319
_PROFILE_X_RANGE = (244, 274)
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}\Z")


def validate_matched_inputs(
    candidates: Mapping[str, Mapping[str, str | Path]],
) -> tuple[str, ...]:
    """Validate distinct candidate labels and one distinct PNG for each view."""
    if not candidates:
        raise ValueError("at least one candidate is required")

    labels = tuple(candidates)
    folded_labels = set()
    input_paths = set()
    view_sizes = {}
    for label in labels:
        if not isinstance(label, str) or not _LABEL.fullmatch(label):
            raise ValueError(f"unsafe candidate label: {label!r}")
        folded = label.casefold()
        if folded in folded_labels:
            raise ValueError("candidate labels must be distinct ignoring case")
        folded_labels.add(folded)

        views = candidates[label]
        if set(views) != set(FIVE_VIEWS):
            raise ValueError(f"{label!r} must provide exactly {FIVE_VIEWS}")
        for view in FIVE_VIEWS:
            path = Path(views[view]).expanduser().resolve()
            if path.suffix.lower() != ".png" or not path.is_file():
                raise ValueError(f"{label!r} {view} input must be an existing PNG: {path}")
            if path in input_paths:
                raise ValueError("each candidate/view must use a distinct input file")
            input_paths.add(path)
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    if image.width <= 0 or image.height <= 0:
                        raise ValueError("PNG dimensions must be positive")
                    size = image.size
                expected_size = view_sizes.setdefault(view, size)
                if size != expected_size:
                    raise ValueError(f"all candidates must have matched {view} dimensions")
            except (OSError, SyntaxError) as error:
                raise ValueError(f"invalid PNG for {label!r} {view}: {path}") from error
    return labels


def count_profile_row_darkening(
    bare: str | Path | Image.Image,
    finished: str | Path | Image.Image,
    *,
    row: int = _PROFILE_ROW,
    x_range: tuple[int, int] = _PROFILE_X_RANGE,
    threshold: int = 20,
) -> int:
    """Count landmark pixels darkened by more than threshold in red."""
    if row < 0 or len(x_range) != 2 or x_range[0] < 0 or x_range[1] < x_range[0]:
        raise ValueError("invalid profile landmark bounds")
    if not 0 <= threshold < 256:
        raise ValueError("threshold must be in [0, 255]")

    def opened(value: str | Path | Image.Image) -> Image.Image:
        if isinstance(value, Image.Image):
            return value.convert("RGB")
        with Image.open(value) as image:
            return image.convert("RGB")

    bare_image, finished_image = opened(bare), opened(finished)
    if bare_image.size != finished_image.size:
        raise ValueError("bare and finished profiles must have matching dimensions")
    left, right = x_range
    if row >= bare_image.height or right >= bare_image.width:
        raise ValueError("profile image does not contain the requested landmark")
    bare_pixels, finished_pixels = bare_image.load(), finished_image.load()
    return sum(
        bare_pixels[x, row][0] - finished_pixels[x, row][0] > threshold
        for x in range(left, right + 1)
    )


def measure_profile_gap(
    bare: str | Path | Image.Image,
    finished: str | Path | Image.Image,
    *,
    row: int = _PROFILE_ROW,
    x_range: tuple[int, int] = _PROFILE_X_RANGE,
    threshold: int = 20,
) -> int:
    """Return median clear pixels above the estimated ear rim across columns.

    A profile edge is a run of at least two pixels darkened in the finished
    render relative to its registered bare render. Single-pixel marks and
    below-threshold shading do not terminate the gap. The rim row itself is
    excluded; ``x_range`` is inclusive.
    """
    if row < 0 or len(x_range) != 2 or x_range[0] < 0 or x_range[1] < x_range[0]:
        raise ValueError("invalid profile landmark bounds")
    if not 0 <= threshold < 256:
        raise ValueError("threshold must be in [0, 255]")

    def opened(value: str | Path | Image.Image) -> Image.Image:
        if isinstance(value, Image.Image):
            return value.convert("RGB")
        with Image.open(value) as image:
            return image.convert("RGB")

    bare_image, finished_image = opened(bare), opened(finished)
    if bare_image.size != finished_image.size:
        raise ValueError("bare and finished profiles must have matching dimensions")
    left, right = x_range
    if row >= bare_image.height or right >= bare_image.width:
        raise ValueError("profile image does not contain the requested landmark")
    bare_pixels, finished_pixels = bare_image.load(), finished_image.load()

    def darkened(x: int, y: int) -> bool:
        return max(
            bare_pixels[x, y][channel] - finished_pixels[x, y][channel]
            for channel in range(3)
        ) > threshold

    gaps = []
    for x in range(left, right + 1):
        edge_y = None
        for y in range(row - 1, 0, -1):
            if darkened(x, y) and darkened(x, y - 1):
                edge_y = y
                break
        gaps.append(row if edge_y is None else row - edge_y - 1)
    return int(median(gaps))


def _rgb_copy(source: str | Path) -> Image.Image:
    with Image.open(source) as image:
        image.load()
        return image.convert("RGB")


def _save_png(image: Image.Image, target: Path) -> None:
    image.convert("RGB").save(target, format="PNG", optimize=True)


def create_blind_batch(
    candidates: Mapping[str, Mapping[str, str | Path]],
    guides: Mapping[str, str | Path],
    batch_dir: str | Path,
    key_path: str | Path,
    *,
    seed: int | None = None,
) -> dict[str, object]:
    """Create a fresh, local-only anonymous batch and its separately stored key.

    Candidate label-to-file mappings are written only to key_path. The returned
    directory contains guide copies, full-resolution native view copies, and
    one contact sheet per anonymous code. Existing output paths are never
    replaced. This function performs no publishing or network access.
    """
    labels = validate_matched_inputs(candidates)
    if not set(guides) <= {"original", "inferred"} or "original" not in guides:
        raise ValueError("guides must contain 'original' and may contain 'inferred'")
    guide_paths = {}
    for name in ("original", "inferred"):
        if name not in guides:
            continue
        path = Path(guides[name]).expanduser().resolve()
        if path.suffix.lower() != ".png" or not path.is_file():
            raise ValueError(f"{name} guide must be an existing PNG")
        if path in {Path(p).expanduser().resolve() for views in candidates.values() for p in views.values()}:
            raise ValueError("guide and candidate inputs must be distinct files")
        with Image.open(path) as image:
            image.verify()
        guide_paths[name] = path
    if "inferred" in guide_paths and guide_paths["original"] == guide_paths["inferred"]:
        raise ValueError("original and inferred guides must be distinct files")

    destination = Path(batch_dir).expanduser().resolve()
    key = Path(key_path).expanduser().resolve()
    if destination == key or destination in key.parents or key in destination.parents:
        raise ValueError("batch directory and key must be separate paths")
    if destination.exists() or key.exists():
        raise FileExistsError("batch directory and key path must both be fresh")
    destination.parent.mkdir(parents=True, exist_ok=True)
    key.parent.mkdir(parents=True, exist_ok=True)

    order = list(labels)
    if seed is None:
        secrets.SystemRandom().shuffle(order)
        nonce = secrets.token_hex(8).upper()
    else:
        import random

        random.Random(seed).shuffle(order)
        nonce = f"{seed & 0xFFFFFFFF:08X}"
    codes = tuple(f"{nonce}-{index + 1:02d}" for index in range(len(order)))
    destination.mkdir()
    key_created = False
    try:
        with key.open("x", encoding="utf-8") as key_file:
            key_created = True
            for code, label in zip(codes, order):
                source_list = " ".join(str(Path(candidates[label][view]).resolve()) for view in FIVE_VIEWS)
                key_file.write(f"{code}\t{label}\t{source_list}\n")

        for guide_name, source in guide_paths.items():
            _save_png(_rgb_copy(source), destination / f"{guide_name}-guide.png")

        for code, label in zip(codes, order):
            native = {}
            for view in FIVE_VIEWS:
                image = _rgb_copy(candidates[label][view])
                native[view] = image
                _save_png(image, destination / f"{code}-{view}.png")
            sheet = Image.new("RGB", (1440, 864), "white")
            draw = ImageDraw.Draw(sheet)
            for index, view in enumerate(FIVE_VIEWS):
                column, row = index % 3, index // 3
                x, y = column * 480, row * 432
                preview = native[view].copy()
                preview.thumbnail((464, 392), Image.Resampling.LANCZOS)
                sheet.paste(preview, (x + (480 - preview.width) // 2, y + 28))
                draw.text((x + 12, y + 8), view, fill="black")
            draw.text((972, 440), code, fill="black")
            _save_png(sheet, destination / f"{code}-sheet.png")

        return {"batch_dir": destination, "key_path": key, "codes": codes}
    except Exception:
        for path in destination.iterdir():
            path.unlink()
        destination.rmdir()
        if key_created and key.exists():
            key.unlink()
        raise
