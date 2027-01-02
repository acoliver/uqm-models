import cv2 as cv
import numpy as np

from opal import finish, recovery as r
from opal.fall import drape

atlas = r.s.portrait_texture()
r.s.still.portrait_texture = lambda: atlas
finish.waves = drape.waves
r.groom = finish.draw
views = [r.portrait(yaw) for yaw in (0, 35, 70)]
sheet = np.hstack([pair[0] for pair in views])
assert cv.imwrite('opal/fall/study.jpg', sheet[:, :, ::-1],
                  [cv.IMWRITE_JPEG_QUALITY, 96])
print('Rendered front, three-quarter and oblique views:', sheet.shape)
