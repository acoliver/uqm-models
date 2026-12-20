"""Create matched still and animated A/B review sheets from saved renders."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "scratch/human-lab/joints/live"
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_ROOT
variants = ("disabled", "t06_existing", "live")
motions = ("held", "fold_target", "perturbed_intermediate", "release")
labels = {"disabled": "centre-line OFF", "t06_existing": "t06 existing", "live": "LIVE bone-driven"}
font = ImageFont.load_default(size=22)


def panel(motion):
    images = [Image.open(ROOT / f"{variant}__{motion}.png").convert("RGB") for variant in variants]
    width, height = images[0].size
    output = Image.new("RGB", (width * len(variants), height + 42), (35, 38, 43))
    draw = ImageDraw.Draw(output)
    for index, (image, variant) in enumerate(zip(images, variants)):
        output.paste(image, (index * width, 42))
        draw.text((index * width + 14, 10), labels[variant], font=font, fill=(240, 240, 240))
    return output


fold = panel("fold_target")
fold.save(ROOT / "fold_target_side_by_side.png")
frames = [panel(motion) for motion in motions]
frames[0].save(ROOT / "bone_driven_motion.gif", save_all=True, append_images=frames[1:], duration=700, loop=0, optimize=True)
print("LIVE_REVIEW_DONE", ROOT / "fold_target_side_by_side.png", ROOT / "bone_driven_motion.gif")
