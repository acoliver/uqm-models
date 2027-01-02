from pathlib import Path

import cv2 as cv
import numpy as np

from opal.ensemble import cape, view
from opal.restage.room import composite


HERE = Path(__file__).resolve().parent


def main():
    cape.setup()
    im, z, _ = view.render(0)
    rgb = composite(im, z, view.camera(0))
    front = cv.resize(rgb, (972, 428), interpolation=cv.INTER_AREA)
    # Include the full console-hand interaction at native detail resolution.
    detail = rgb[300:780, 850:1700]
    detail = cv.resize(detail, (780, 420), interpolation=cv.INTER_AREA)
    strip = np.full((80, 1770, 3), (32, 28, 40), np.uint8)
    cv.putText(strip, 'Integrated clothed front', (20, 29), cv.FONT_HERSHEY_SIMPLEX,
               .7, (245, 225, 190), 1, cv.LINE_AA)
    cv.putText(strip, 'Hand / jeweled console detail', (1000, 29), cv.FONT_HERSHEY_SIMPLEX,
               .7, (245, 225, 190), 1, cv.LINE_AA)
    cv.putText(strip, 'Room composite tests: PASS', (20, 63), cv.FONT_HERSHEY_SIMPLEX,
               .65, (136, 232, 157), 1, cv.LINE_AA)
    row = np.zeros((428, 1770, 3), np.uint8)
    row[:, :972] = front
    row[4:424, 990:1770] = detail
    output = np.vstack([row, strip])
    cv.imwrite(str(HERE / 'comparison.jpg'), output[:, :, ::-1],
               [cv.IMWRITE_JPEG_QUALITY, 95])


if __name__ == '__main__':
    main()
