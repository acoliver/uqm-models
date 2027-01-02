"""Room plate, jeweled console, and soft support-contact shading for Opal."""
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from opal.ensemble import view

HERE = Path(__file__).resolve().parent
Q = HERE.parents[1]
HEIGHT, WIDTH = 856, 1944


@lru_cache(maxsize=1)
def _plate():
    room = cv.imread(str(Q / 'keelscene/back.png'), cv.IMREAD_COLOR)
    if room is None:
        raise FileNotFoundError(Q / 'keelscene/back.png')
    room = cv.cvtColor(room, cv.COLOR_BGR2RGB).astype(np.float32)
    if room.shape[:2] != (HEIGHT, WIDTH):
        room = cv.resize(room, (WIDTH, HEIGHT), interpolation=cv.INTER_AREA)
    y, x = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    edge = 236 + 32 * np.cos(x / 363) - 125 * np.exp(-((x - 1792) / 253) ** 2)
    alpha = np.clip((edge - y * .5) / 3, 0, 1)[..., None]
    return alpha, room


@lru_cache(maxsize=1)
def _panel():
    path = Q / 'keelroom/panel.npz'
    with np.load(path) as source:
        panel = {key: source[key].copy() for key in ('v', 'f', 'rgb', 'metal')}
    panel['v'][:, 0] -= 75
    panel['v'][:, 2] += 235
    return panel


def _lit_panel(panel, camera):
    vertices = panel['v'].astype(np.float64)
    faces = panel['f'].astype(np.int32)
    normals = view.s.normals(vertices, faces)
    view_dir = camera[:3, 2]
    normals[normals @ view_dir < 0] *= -1
    key = np.array([-.58, .76, .55])
    key /= np.linalg.norm(key)
    diffuse = np.maximum(normals @ key, 0)
    half = view_dir + key
    half /= max(np.linalg.norm(half), 1e-9)
    spec = np.maximum(normals @ half, 0)
    metal = panel['metal'][:, None]
    rgb = panel['rgb'].astype(np.float32)
    return np.clip(rgb * (.46 + .60 * diffuse[:, None]) + (metal * spec[:, None] ** 28) * [244, 215, 179], 0, 255)


def _draw_panel(image, body_z, camera):
    panel = _panel()
    faces = panel['f'].astype(np.int32)
    projected = panel['v'] @ camera[:3] + camera[3]
    z, tri, bary = view.s.raster(projected, faces, WIDTH, HEIGHT)
    # Expand the posed silhouette slightly to cover raster edge cracks at both
    # elbows and hands; no raised console triangle may leak through a contact.
    body = cv.dilate(np.isfinite(body_z).astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
    visible = (tri >= 0) & ~body
    if visible.any():
        ids = tri[visible]
        colors = _lit_panel(panel, camera)
        pix = np.einsum('ij,ijk->ik', bary[visible], colors[faces[ids]])
        image[visible] = pix


def _contact_shadow(image, body_z):
    body = np.isfinite(body_z).astype(np.float32)
    # This silhouette shadow anchors the seated body to the couch without
    # altering the rendered body or requiring a second posed mesh.
    shadow = cv.GaussianBlur(body, (0, 0), 9)
    shadow = np.roll(shadow, 7, axis=0)
    body_pixels = np.isfinite(body_z)
    factor = np.clip(.38 * shadow, 0, .38)
    image[~body_pixels] *= (1 - factor[~body_pixels, None])


def composite(im, z, c):
    """Return the posed character over the room and jeweled console as RGB float32."""
    image = np.asarray(im, dtype=np.float32).copy()
    depth = np.asarray(z)
    camera = np.asarray(c, dtype=np.float64)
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
    return image.astype(np.float32, copy=False)
