"""Register the painted uniform to the fixed Tern station camera, in RGB."""

import numpy as np
from PIL import Image


# Trace inside the planet rim and window rail, through the belt and pocket edges.
# Each cross-section is (painting row, left seam, right seam).
_OUTLINE = (
    (650, 385, 715), (659, 380, 721), (665, 381, 720), (672, 390, 709),
    (680, 386, 713), (692, 383, 715), (712, 380, 718), (728, 380, 718),
    (740, 376, 724), (760, 369, 730), (776, 362, 732), (796, 358, 738),
    (818, 351, 743),
)


def _ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def dress(frame, painting):
    """Return a new station base. Align the tucked hem below both elbows."""
    for image, size in ((frame, (720, 1280, 3)), (painting, (831, 1891, 3))):
        if image.shape != size or image.dtype != np.uint8:
            raise ValueError(f'expected RGB uint8 with shape {size}')

    # Keep the shirt at the torso width, with a little room for the belt loops.
    y, x = np.mgrid[605:720, 470:810]
    u = 550 + (x - 640) / .835
    v = 710 + (y - 649) / .77
    rows, left, right = np.transpose(_OUTLINE)
    edge = np.minimum(u - np.interp(v, rows, left), np.interp(v, rows, right) - u)
    alpha = _ease((edge + .6) / 1.8) * _ease((y - 605) / 13)

    layer = Image.fromarray(painting).transform(
        (340, 115), Image.Transform.AFFINE,
        (1 / .835, 0, u[0, 0], 0, 1 / .77, v[0, 0]), Image.Resampling.BICUBIC)
    cloth = np.asarray(layer, dtype=float)
    # The painting has a much brighter red planet than the station plate.
    rim = _ease((435 - u) / 55)[..., None]
    warmth = _ease((cloth[..., :1] - cloth[..., 1:2]) / 90)
    cloth *= 1 - rim * warmth * [.44, .19, .12]
    # Exclude the rail's blue fringe where the hip widens below the loops.
    alpha *= _ease((np.interp(v, rows, right) - u) / 3)
    out = frame.copy()
    band = out[605:, 470:810]
    band[:] = np.rint(band + (cloth - band) * alpha[..., None]).astype(np.uint8)
    return out
