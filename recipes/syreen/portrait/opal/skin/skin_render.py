"""Z-tested private Tide portrait renderer for the posed Daybreakfit body."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'studio'))
import still
from render import normals, raster, unit

sys.path.insert(0, str(ROOT.parents[2] / 'tools' / 'human_face'))
import daylight

POSE = ROOT / 'daybreakfit/curve/day-bed.npz'
SIZE = (1895, 830)


@lru_cache(None)
def model():
    with np.load(POSE) as archive:
        return {name: archive[name] for name in archive.files}


def body_vertices():
    return model()['v'].copy()


def portrait_texture():
    texture = still.portrait_texture().copy()
    yy, xx = np.mgrid[:texture.shape[0], :texture.shape[1]]
    keep = np.zeros(texture.shape[:2], np.float32)
    for x, y in ((471., 456.), (970., 420.)):
        tip = np.exp(-((xx-x)/8.)**2-((yy-y)/5.)**2)
        keep = np.maximum(keep, .75*tip)
    texture[..., 3] = 1.-(1.-texture[..., 3])*(1.-keep)
    return texture


def _scene():
    a = model()
    surfaces, _ = still.stage(a)
    return still.prepare(a, surfaces, True)


@lru_cache(None)
def _prepared():
    return _scene()


def camera(yaw: float) -> np.ndarray:
    """Return the fixed studio row camera, with positive depth toward the eye."""
    if not -89. <= float(yaw) <= 89.:
        raise ValueError('yaw must stay inside the visible front hemisphere')
    a = model()
    cam = still.camera(a, 'wide', float(yaw))[1]
    nearest = (_prepared()[0] @ cam[:3] + cam[3])[:, 2].min()
    cam[3, 2] += 1. - nearest
    return cam


def _shade(vals: np.ndarray, labels: np.ndarray, view: np.ndarray,
           yaw: float, material: str) -> np.ndarray:
    if material == 'clay':
        n = unit(vals[:, :3])
        key = np.maximum(n @ unit(np.array([-.42, .78, .46])), 0.)
        fill = np.maximum(n @ unit(np.array([.65, .58, -.47])), 0.)
        return (np.array([76., 80., 87.]) * (.34 + .65*key + .24*fill)[:, None]
                + 12.*np.maximum(n @ view, 0.)[:, None])
    if material != 'shaded':
        raise ValueError("material must be 'shaded' or 'clay'")
    color = still.shade(vals, labels, view)
    body = labels == 0
    if np.any(body):
        points = vals[body, 6:9]
        color[body] = daylight.apply(points, unit(vals[body, :3]), yaw,
                                     vals[body, 11], color[body], daylight.COMMANDER)
    return color


def render(yaw: float, material: str = 'shaded') -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render the real body, returning RGB, positive camera depth, and a 4x3 camera."""
    v, f, labels, attr = _prepared()
    cam = camera(yaw)
    p = v @ cam[:3] + cam[3]
    w, h = SIZE
    depth, indices, bary = raster(p, f, w, h)
    valid_depth = np.isfinite(depth)
    # Existing raster uses -infinity for uncovered samples. The public API uses NaN.
    output_depth = depth.astype(np.float32, copy=True)
    output_depth[~valid_depth] = np.nan
    output = np.empty((h, w, 3), np.uint8)
    bg_y, bg_x = np.mgrid[0:h, 0:w]
    pool = np.exp(-((bg_x/w-.66)/.37)**2-((bg_y/h-.27)/.58)**2)
    warm = np.exp(-((bg_x/w-.13)/.15)**2-((bg_y/h-.42)/.4)**2)
    backdrop = np.zeros((h, w, 3), np.float32) + [14., 13., 24.]
    backdrop += pool[..., None]*[34., 54., 77.]
    backdrop += warm[..., None]*[64., 37., 22.]
    for top in range(0, h, 32):
        bottom = min(top+32, h)
        idx = indices[top:bottom]
        mask = idx >= 0
        pixels = backdrop[top:bottom].copy()
        tri = idx[mask]
        if len(tri):
            values = np.einsum('ij,ijk->ik', bary[top:bottom][mask], attr[f[tri]])
            pixels[mask] = _shade(values, labels[tri], cam[:3, 2], yaw, material)
        output[top:bottom] = np.rint(pixels).clip(0, 255).astype(np.uint8)
    return output, output_depth, cam


def save_views(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    panels = []
    for yaw in (0., 35., 70.):
        rgb, _, _ = render(yaw)
        panel = Image.fromarray(rgb).resize((400, 175), Image.Resampling.LANCZOS)
        canvas = Image.new('RGB', (400, 520), (12, 13, 23))
        canvas.paste(panel, (0, 172))
        panels.append(canvas)
    sheet = Image.new('RGB', (1200, 520))
    for x, panel in enumerate(panels):
        sheet.paste(panel, (x*400, 0))
    sheet.save(directory / 'portrait.jpg', quality=94, subsampling=0)
    front, _, _ = render(0.)
    Image.fromarray(front).save(directory / 'front.png')
    clay = Image.new('RGB', (1200, 520))
    for x, yaw in enumerate((0., 35., 70.)):
        rgb, _, _ = render(yaw, 'clay')
        panel = Image.fromarray(rgb).resize((400, 175), Image.Resampling.LANCZOS)
        clay.paste(panel, (x*400, 172))
    clay.save(directory / 'clay.jpg', quality=94, subsampling=0)


if __name__ == '__main__':
    save_views(Path(__file__).resolve().parent / 'output')
