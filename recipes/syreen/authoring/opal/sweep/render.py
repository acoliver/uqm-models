"""Render private clothed ensemble views for tip and nape review."""

from pathlib import Path

import cv2 as cv
import numpy as np

from opal.ensemble import cape, view
from opal.sweep.tips import refine


OUT = Path(__file__).resolve().parent


def main():
    cape.setup()
    hair = refine(cape.groom())
    view.groom = lambda: hair
    panels = []
    for angle in (0, 32, 160):
        image, _, _ = view.render(angle)
        rgb = image.clip(0, 255).astype(np.uint8)
        reduced = cv.resize(rgb, (972, 428), interpolation=cv.INTER_AREA)
        panels.append(reduced[:, :, ::-1])
        if angle == 0:
            cv.imwrite(str(OUT / 'front.jpg'), rgb[30:812, 924:1934, ::-1],
                       [cv.IMWRITE_JPEG_QUALITY, 96])
    cv.imwrite(str(OUT / 'comparison.jpg'), np.vstack(panels),
               [cv.IMWRITE_JPEG_QUALITY, 96])


if __name__ == '__main__':
    main()
