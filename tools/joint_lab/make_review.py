"""Build a labeled visual matrix and comparison loop from Blender render outputs."""

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

VARIANTS = ("A_neutral_no_fold", "B_legacy_fold", "C_saved_V18_only_incomplete_t06")
MOTIONS = ("neutral", "open_bend_65", "fold_target", "fold_mid_release", "release")


def make_review(directory):
    directory = Path(directory).resolve()
    font = ImageFont.load_default()
    images = {}
    for motion in MOTIONS:
        for variant in VARIANTS:
            path = directory / f"{variant}__{motion}.png"
            with Image.open(path) as image:
                images[variant, motion] = image.convert("RGB")
    width, height = next(iter(images.values())).size
    label_h, row_h = 26, height + 20
    sheet = Image.new("RGB", (3 * width, len(MOTIONS) * row_h + label_h), "#f0f0f0")
    draw = ImageDraw.Draw(sheet)
    for col, variant in enumerate(VARIANTS):
        draw.text((col * width + 8, 6), variant, fill="#111111", font=font)
    for row, motion in enumerate(MOTIONS):
        y = label_h + row * row_h
        for col, variant in enumerate(VARIANTS):
            sheet.paste(images[variant, motion], (col * width, y))
            draw.text((col * width + 8, y + height + 3), motion, fill="#111111", font=font)
    sheet.save(directory / "comparison.png", optimize=True)

    frames = []
    for motion in MOTIONS:
        frame = Image.new("RGB", (3 * width, height + label_h), "#f0f0f0")
        draw = ImageDraw.Draw(frame)
        for col, variant in enumerate(VARIANTS):
            draw.text((col * width + 8, 6), f"{variant} | {motion}", fill="#111111", font=font)
            frame.paste(images[variant, motion], (col * width, label_h))
        frames.append(frame)
    frames[0].save(directory / "motion_comparison.gif", save_all=True,
                   append_images=frames[1:], duration=850, loop=0, optimize=True)

    with (directory / "metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = [r for r in rows if r["motion"] in ("neutral", "open_bend_65", "fold_target", "fold_mid_release", "release")]
    summary = directory / "comparison_summary.csv"
    fields = ("variant", "motion", "elbow_bend_deg", "wrist_drift_m", "section_area_m2",
              "section_depth_m", "section_width_m", "elbow_crease_p95_deg", "elbow_crease_max_deg",
              "edge_stretch_p95", "edge_stretch_max", "self_intersection_pairs",
              "legacy_v7_value", "legacy_v8_value", "v18_field_value")
    with summary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in selected)
    print("JOINT_LAB_REVIEW_DONE", directory / "comparison.png", directory / "motion_comparison.gif")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    make_review(parser.parse_args().directory)
