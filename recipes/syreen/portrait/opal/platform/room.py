"""Private platform integration for Opal's clothed console-room composition."""
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from opal.ensemble import view
from opal.restage import room as restage_room

HEIGHT, WIDTH = 856, 1944
Q = view.Q


@lru_cache(maxsize=1)
def _plate():
    scene_alpha, scene = restage_room._plate()
    floor = cv.imread(str(Q / 'keelroom/back.png'), cv.IMREAD_COLOR)
    if floor is None:
        raise FileNotFoundError(Q / 'keelroom/back.png')
    floor = cv.cvtColor(floor, cv.COLOR_BGR2RGB).astype(np.float32)
    if floor.shape[:2] != (HEIGHT, WIDTH):
        floor = cv.resize(floor, (WIDTH, HEIGHT), interpolation=cv.INTER_AREA)
    # Keep the room image below the scene plate only where the soft plate edge fades.
    alpha = np.asarray(scene_alpha, dtype=np.float32)
    scene = np.asarray(scene, dtype=np.float32)
    return alpha, floor * (1 - alpha) + scene * alpha


def _draw_panel(image, body_z, camera):
    panel = restage_room._panel()
    faces = panel['f'].astype(np.int32)
    projected = panel['v'] @ camera[:3] + camera[3]
    panel_z, tri, bary = view.s.raster(projected, faces, WIDTH, HEIGHT)
    body_depth = np.asarray(body_z)
    # The panel is allowed to paint only rasterized fragments in front of the body.
    visible = (tri >= 0) & (~np.isfinite(body_depth) | (panel_z > body_depth))
    if not visible.any():
        return
    colors = np.clip(restage_room._lit_panel(panel, camera), 0, 255)
    ids = tri[visible]
    pixel_colors = np.einsum('ij,ijk->ik', bary[visible], colors[faces[ids]])
    image[visible] = np.clip(pixel_colors, 0, 255)


def _contact_shadow(image, body_z):
    body = np.isfinite(body_z).astype(np.float32)
    shadow = cv.GaussianBlur(body, (0, 0), 7.5)
    shadow = np.roll(shadow, 5, axis=0)
    outside = body == 0
    amount = np.clip(shadow * 0.30, 0, 0.30)
    image[outside] *= 1 - amount[outside, None]


def composite(im, z, camera):
    """Composite the actual posed render with room floor and depth-correct console."""
    image = np.asarray(im, dtype=np.float32).copy()
    depth = np.asarray(z)
    camera = np.asarray(camera, dtype=np.float64)
    if image.shape != (HEIGHT, WIDTH, 3) or depth.shape != (HEIGHT, WIDTH):
        raise ValueError('expected a 1944x856 RGB render and matching depth buffer')
    if camera.shape != (4, 3):
        raise ValueError('camera must be a 4x3 view matrix')
    alpha, room = _plate()
    background = ~np.isfinite(depth)
    blended = image * (1 - alpha) + room * alpha
    image[background] = blended[background]
    _draw_panel(image, depth, camera)
    _contact_shadow(image, depth)
    return image


def to_uint8(image):
    """Clamp rendered radiance before conversion to display byte values."""
    return np.clip(image, 0, 255).astype(np.uint8)


def render_comparison(path=None):
    """Write a compact whole-frame and hand-contact review image."""
    from opal.ensemble import cape

    cape.setup()
    im, z, _ = view.render(0)
    rgb = composite(im, z, view.camera(0))
    whole = cv.resize(to_uint8(rgb), (972, 428), interpolation=cv.INTER_AREA)
    detail = rgb[310:790, 850:1710]
    detail = cv.resize(to_uint8(detail), (780, 420), interpolation=cv.INTER_AREA)
    strip = np.full((80, 1770, 3), (32, 28, 40), dtype=np.uint8)
    cv.putText(strip, 'Clothed room + console', (20, 29), cv.FONT_HERSHEY_SIMPLEX,
               .7, (245, 225, 190), 1, cv.LINE_AA)
    cv.putText(strip, 'Hand contact detail', (1000, 29), cv.FONT_HERSHEY_SIMPLEX,
               .7, (245, 225, 190), 1, cv.LINE_AA)
    output = np.zeros((508, 1770, 3), dtype=np.uint8)
    output[:428, :972] = whole
    output[4:424, 990:1770] = detail
    output[428:] = strip
    destination = Path(path) if path is not None else Path(__file__).resolve().parent / 'comparison.jpg'
    destination.parent.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(destination), output[:, :, ::-1], [cv.IMWRITE_JPEG_QUALITY, 94])
    return destination
