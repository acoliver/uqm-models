"""Command-line entry point for assembling a rigged body and a keyed face."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


class AssemblyPaths:
    def __init__(self, body: Path, face: Path, output_dir: Path, anchors: Path | None,
                 reference: Path | None, blender: Path | None):
        self.body = body
        self.face = face
        self.output_dir = output_dir
        self.anchors = anchors
        self.reference = reference
        self.blender = blender


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", type=Path, required=True, help="calibrated body Blender file")
    parser.add_argument("--face", type=Path, required=True, help="appendable face Blender file")
    parser.add_argument("--output-dir", type=Path, required=True, help="directory for blend, renders, and audit")
    parser.add_argument("--anchors", type=Path, help="optional JSON anchor/trim override")
    parser.add_argument("--reference", type=Path, help="optional original concept image for comparison sheets")
    parser.add_argument("--blender", type=Path, help="Blender 4.5 executable (default: blender on PATH)")
    return parser


def resolve_paths(args: argparse.Namespace) -> AssemblyPaths:
    blender = args.blender or (Path(shutil.which("blender")) if shutil.which("blender") else None)
    return AssemblyPaths(args.body.expanduser().resolve(), args.face.expanduser().resolve(),
                         args.output_dir.expanduser().resolve(),
                         args.anchors.expanduser().resolve() if args.anchors else None,
                         args.reference.expanduser().resolve() if args.reference else None,
                         blender.expanduser().resolve() if blender else None)


def _make_motion_gif(output_dir: Path) -> None:
    from PIL import Image

    frames = sorted((output_dir / "motion-frames").glob("frame-*.png"))
    if not frames:
        raise RuntimeError("Blender completed without motion frames")
    images = [Image.open(frame).convert("RGB") for frame in frames]
    images[0].save(output_dir / "Human-motion.gif", save_all=True, append_images=images[1:],
                   duration=83, loop=0, optimize=True, disposal=2)
    for image in images:
        image.close()


def _make_study(output_dir: Path, reference: Path | None) -> None:
    from PIL import Image, ImageDraw, ImageFont

    frame_dir = output_dir / "motion-frames"
    choices = (("Neutral", frame_dir / "frame-001.png"),
               ("Elbow flexion", frame_dir / "frame-019.png"),
               ("Head turn", frame_dir / "frame-037.png"),
               ("Face / jaw", frame_dir / "frame-043.png"))
    if any(not image.is_file() for _, image in choices):
        raise RuntimeError("motion study frames are missing")
    font = ImageFont.load_default()
    cell_w, cell_h, header = 320, 360, 24
    columns = 6 if reference is not None else 5
    sheet = Image.new("RGB", (cell_w * columns, cell_h + header + 168), (230, 228, 222))
    draw = ImageDraw.Draw(sheet)
    for index, (label, path) in enumerate(choices):
        image = Image.open(path).convert("RGB")
        image.thumbnail((cell_w, cell_h))
        x = index * cell_w
        draw.text((x + 10, 5), label, fill=(25, 25, 25), font=font)
        sheet.paste(image, (x + (cell_w - image.width) // 2, header))
        image.close()
    torso = Image.open(output_dir / "assembled_front.png").convert("RGB")
    torso.thumbnail((cell_w, cell_h))
    draw.text((4 * cell_w + 10, 5), "Full assembled torso", fill=(25, 25, 25), font=font)
    sheet.paste(torso, (4 * cell_w + (cell_w - torso.width) // 2, header))
    torso.close()
    if reference is not None:
        hero = Image.open(reference).convert("RGB")
        hero.thumbnail((cell_w - 20, cell_h - 20))
        x = 4 * cell_w
        draw.text((x + 10, 5), "Commander hero reference", fill=(25, 25, 25), font=font)
        sheet.paste(hero, (x + (cell_w - hero.width) // 2, header + (cell_h - hero.height) // 2))
        hero.close()
    for index, (label, path) in enumerate(choices):
        image = Image.open(path).convert("RGB")
        face = image.crop((150, 40, 330, 220)).resize((144, 144))
        x = index * cell_w
        draw.text((x + 10, cell_h + header + 6), f"{label} face detail", fill=(25, 25, 25), font=font)
        sheet.paste(face, (x + 88, cell_h + header + 25))
        image.close()
        face.close()
    sheet.save(output_dir / "study.png")
    sheet.close()


def _make_comparisons(output_dir: Path, reference: Path | None) -> None:
    if reference is None:
        return
    if not reference.is_file():
        raise SystemExit(f"reference image does not exist: {reference}")
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default()
    for view in ("front", "quarter", "profile"):
        assembled = Image.open(output_dir / f"assembled_{view}.png").convert("RGB")
        concept = Image.open(reference).convert("RGB")
        concept.thumbnail(assembled.size)
        canvas = Image.new("RGB", (assembled.width * 2, assembled.height + 32), (235, 235, 235))
        canvas.paste(assembled, (0, 32))
        canvas.paste(concept, (assembled.width + (assembled.width - concept.width) // 2,
                               32 + (assembled.height - concept.height) // 2))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), f"Assembled {view}", fill=(20, 20, 20), font=font)
        qualifier = "original concept image" if view == "front" else "same original concept image; no view-matched concept supplied"
        draw.text((assembled.width + 12, 8), qualifier, fill=(20, 20, 20), font=font)
        canvas.save(output_dir / f"comparison_{view}.png")
        assembled.close()
        concept.close()
        canvas.close()


def _make_neck_review(output_dir: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    front = Image.open(output_dir / "assembled_front.png").convert("RGB")
    quarter = Image.open(output_dir / "assembled_quarter.png").convert("RGB")
    fold = Image.open(output_dir / "fold.png").convert("RGB")
    width, height, header = 440, 500, 28
    sheet = Image.new("RGB", (width * 3, height + header), (226, 226, 226))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    close = front.crop((int(front.width * 0.22), int(front.height * 0.10),
                        int(front.width * 0.78), int(front.height * 0.68)))
    cells = (("Front: complete torso", front), ("Neck / chest detail", close),
             ("F19 fold", fold))
    for index, (label, image) in enumerate(cells):
        image.thumbnail((width - 12, height - 12))
        draw.text((index * width + 10, 7), label, fill=(24, 24, 24), font=font)
        sheet.paste(image, (index * width + (width - image.width) // 2,
                            header + (height - image.height) // 2))
        image.close()
    sheet.save(output_dir / "neck-review.png")
    sheet.close()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = resolve_paths(args)
    for label, path in (("body", paths.body), ("face", paths.face)):
        if not path.is_file():
            raise SystemExit(f"{label} blend does not exist: {path}")
    for label, path in (("anchor override", paths.anchors), ("reference image", paths.reference)):
        if path and not path.is_file():
            raise SystemExit(f"{label} does not exist: {path}")
    if paths.blender is None or not paths.blender.is_file():
        raise SystemExit("Blender executable not found; pass --blender /path/to/blender")
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("build_scene.py")
    command = [str(paths.blender), "-b", "--threads", "2", "--python-exit-code", "1",
               "--python", str(script), "--", str(paths.body), str(paths.face),
               str(paths.output_dir), str(paths.anchors or "")]
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("BLENDER_USER_RESOURCES", str(Path.home() / ".config" / "blender"))
    result = subprocess.run(command, env=env, check=False)
    if result.returncode == 0:
        _make_motion_gif(paths.output_dir)
        _make_comparisons(paths.output_dir, paths.reference)
        _make_study(paths.output_dir, paths.reference)
        _make_neck_review(paths.output_dir)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
