from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from opal.enamel import speech
from opal.skin import skin_render as s
from estuary.material import closed_atlas


def render(key, index, atlas, still):
    body, _, _, _ = speech._inputs()
    mouth = speech.frame(key, index)
    oral_offset = len(mouth["v"])
    combined_v = np.vstack((mouth["v"], mouth["oral"]))
    combined_f = np.vstack((mouth["f"], mouth["oral_f"] + oral_offset))
    scene_input = dict(body)
    scene_input["v"] = combined_v
    scene_input["f"] = combined_f
    scene = still.prepare(scene_input, [], True)
    v, f, labels, attr = scene
    labels[len(mouth["f"]):] = 1
    attr[oral_offset:, 6:9] = mouth["oral"]
    scene = (v, f, labels, attr)
    size, camera = still.camera(scene_input, "portrait", 0)
    return np.asarray(still.expose(scene, camera, size, 1)), mouth


def main():
    still = s.still
    atlas = closed_atlas(still.portrait_texture())
    still.portrait_texture = lambda: atlas
    source = np.load(s.ROOT / "tidalvoice/003.npz", allow_pickle=False)
    closed_i = int(np.flatnonzero(source["aperture"] == 0)[0])
    open_i = int(np.argmax(source["aperture"]))
    images = []
    for i, label in ((closed_i, "closed"), (open_i, "open")):
        image, _ = render("003", i, atlas, still)
        image = Image.fromarray(np.asarray(image))
        # Keep a common crop and shared scene depth; no mouth or smile graphics are added.
        image = image.crop((900, 850, 1460, 1310)).resize((280, 230), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (280, 252), (16, 15, 20))
        canvas.paste(image, (0, 22))
        ImageDraw.Draw(canvas).text((8, 5), f"003 {label} - native pose + 3D oral", fill=(235, 232, 224))
        images.append(canvas)
    sheet = Image.new("RGB", (560, 252), (16, 15, 20))
    sheet.paste(images[0], (0, 0))
    sheet.paste(images[1], (280, 0))
    sheet.save(Path(__file__).with_name("comparison.jpg"), quality=91, optimize=True)


if __name__ == "__main__":
    main()
