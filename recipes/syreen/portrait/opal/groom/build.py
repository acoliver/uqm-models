"""Build strand arrays and the private three-angle groom review image."""

import numpy as np
from PIL import Image

from groom import STRANDS_PATH, build_groom, draw


def camera(target, forward, up):
    forward = np.asarray(forward, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    right = np.cross(up, forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    scale = 2.0
    return np.stack((right * scale, up * scale, forward, target))


def main():
    hair = build_groom()
    np.savez_compressed(STRANDS_PATH, **hair)
    target = np.array([390.0, 192.0, 92.0])
    views = [
        camera(target, [0, 1, 0], [0, 0, 1]),
        camera(target, [0, 0, 1], [0, 1, 0]),
        camera(target, [1, 0, 0], [0, 0, 1]),
    ]
    panels = []
    for cam in views:
        rgb = np.full((620, 620, 3), [14, 18, 25], dtype=np.uint8)
        depth = np.full((620, 620), -np.inf, dtype=np.float32)
        image, _ = draw(rgb, depth, cam, hair["points"], hair["colors"], radius=0)
        panels.append(Image.fromarray(image))
    sheet = Image.new("RGB", (1860, 620), (14, 18, 25))
    for index, panel in enumerate(panels):
        sheet.paste(panel, (620 * index, 0))
    sheet.save(STRANDS_PATH.parent / "groom.jpg", quality=95, subsampling=0)
    print(f"wrote {len(hair['points'])} 3D strands and three-angle groom.jpg")
    print(f"orange strands: {int(hair['orange'].sum())}")


if __name__ == "__main__":
    main()
