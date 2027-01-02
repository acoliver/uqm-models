"""Render reduced front, quarter, and rear views of the private hair extension."""
from pathlib import Path

import cv2 as cv
import numpy as np

from opal.ensemble import view
from opal.mantle import rear


HERE = Path(__file__).resolve().parent


def main() -> None:
    updated = rear.extend(view.groom())
    view.groom = lambda: updated
    panels = []
    for angle in (0, 32, 160):
        image, _, _ = view.render(angle)
        image = image.clip(0, 255).astype(np.uint8)[:, :, ::-1]
        panels.append(cv.resize(image, (972, 428), interpolation=cv.INTER_AREA))
    comparison = np.vstack(panels)
    if not cv.imwrite(str(HERE / 'comparison.jpg'), comparison,
                      [cv.IMWRITE_JPEG_QUALITY, 94]):
        raise RuntimeError('failed to write comparison.jpg')


if __name__ == '__main__':
    main()
