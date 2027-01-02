"""Scalp-rooted, hand-guided wave hair and depth-tested line rendering."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
SCALP_PATH = ROOT / 'daybreakfit/curve/day-bed.npz'
PORT_PATH = ROOT / 'port/talana.npz'

# Each path is a sculpted flow from the center part over the crown/temple and
# into a long side or rear cascade. The asymmetry preserves the higher far temple.
_GUIDES = (
    ((478, 315, 174), (462, 350, 177), (430, 374, 164), (405, 354, 148), (388, 335, 138), (384, 275, 127), (355, 204, 108), (276, 125, 68), (170, 70, 5), (72, 39, -30), (-15, 30, -45)),
    ((480, 315, 174), (495, 352, 181), (520, 378, 171), (545, 357, 155), (565, 336, 139), (574, 282, 121), (592, 211, 98), (610, 136, 55), (635, 72, 2)),
    ((478, 315, 174), (468, 344, 188), (438, 368, 184), (410, 350, 170), (391, 329, 154), (388, 278, 143), (362, 202, 124), (300, 125, 92), (205, 74, 44), (105, 46, 0), (5, 36, -42)),
    ((480, 315, 174), (500, 351, 191), (526, 381, 188), (551, 358, 174), (570, 330, 155), (579, 272, 138), (600, 197, 112), (624, 124, 76), (652, 66, 16)),
    ((478, 315, 174), (477, 344, 194), (470, 368, 198), (448, 374, 189), (420, 359, 178), (398, 333, 162), (390, 278, 148), (367, 198, 127), (311, 125, 98), (218, 70, 55), (112, 42, 6)),
    ((480, 315, 174), (483, 348, 198), (493, 373, 200), (519, 383, 190), (545, 359, 176), (567, 328, 159), (582, 271, 142), (606, 193, 117), (632, 118, 78)),
    ((478, 315, 174), (460, 350, 180), (427, 373, 168), (405, 351, 151), (390, 328, 140), (384, 275, 127), (350, 207, 100), (294, 142, 59), (230, 93, 5), (165, 48, -28)),
    ((480, 315, 174), (505, 352, 184), (535, 377, 169), (557, 349, 146), (575, 318, 128), (585, 263, 105), (603, 191, 75), (625, 120, 28)),
)


def _catmull_rom(control: np.ndarray, samples: int) -> np.ndarray:
    padded = np.concatenate((control[:1], control, control[-1:]), axis=0)
    segments = len(control) - 1
    u = np.linspace(0, segments, samples, dtype=np.float64)
    i = np.minimum(u.astype(np.int32), segments - 1)
    t = (u - i)[:, None]
    p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
    return 0.5 * ((2*p1) + (-p0+p2)*t + (2*p0-5*p1+4*p2-p3)*t*t + (-p0+3*p1-3*p2+p3)*t*t*t)


@lru_cache(maxsize=1)
def _scalp():
    with np.load(SCALP_PATH) as body, np.load(PORT_PATH) as port:
        ids = port['ids'].astype(np.int64)
        if ids.min(initial=0) < 0 or ids.max(initial=0) >= len(body['v']):
            raise ValueError('Talana scalp vertex ids do not index the day-bed mesh')
        return body['v'][ids].astype(np.float64), ids


def build_hair(fibers_per_lock: int = 2200, seed: int = 478315) -> dict[str, np.ndarray]:
    """Build many individually perturbed fibers along authored cubic wave locks."""
    if fibers_per_lock < 1:
        raise ValueError('fibers_per_lock must be positive')
    scalp, scalp_ids = _scalp()
    rng = np.random.default_rng(seed)
    strands, colors, orange, used_ids, widths = [], [], [], [], []
    centers = _GUIDES
    # The center part is covered by close, alternating paths; the outer paths
    # fan rearward across several depth layers to make a broad continuous mass.
    for lock_index, guide_values in enumerate(centers):
        guide = np.asarray(guide_values, dtype=np.float64)
        side = -1.0 if lock_index % 2 == 0 else 1.0
        layer = (lock_index // 2) % 4
        control = guide.copy()
        control[:, 2] += (layer - 1.5) * 8.0
        control[:, 0] += side * np.linspace(0, 18 + layer * 3, len(control))
        path = _catmull_rom(control, 42)
        anchor = path[0]
        distance = np.linalg.norm(scalp - anchor, axis=1)
        local = np.flatnonzero(distance <= np.partition(distance, min(90, len(distance)-1))[min(90, len(distance)-1)] + 1e-6)
        pick = rng.choice(local, size=fibers_per_lock, replace=True)
        root = scalp[pick]
        # Small guide-aligned offsets separate neighboring locks while roots stay
        # exactly on the fitted scalp vertices (not the c_head joint).
        phase = rng.uniform(0, 2*np.pi, fibers_per_lock)
        spread = rng.normal(0, 3.0, (fibers_per_lock, 3))
        spread[:, 2] *= .55
        u = np.linspace(0, 1, len(path))
        offsets = spread[:, None, :] * np.sin(np.pi*u)[None, :, None]
        drift = np.column_stack((np.sin(phase), np.cos(phase), np.sin(phase*0.7)))
        wave = (8.0 + 2.8 * (lock_index % 3)) * np.sin(2*np.pi*u[None, :] * (1.25 + .16*(lock_index%4)) + phase[:, None])
        tangent = np.gradient(path, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-8)
        normal = np.cross(tangent, np.array([0., 0., 1.]))
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        fibers = path[None, :, :] + offsets + wave[:, :, None] * normal[None, :, :]
        fibers += (drift[:, None, :] * (0.8 + 0.8*rng.random((fibers_per_lock, 1)))[:, :, None] * u[None, :, None])
        # Make each wave begin at its own real scalp point and blend into the
        # hand-authored guide over the first few samples.
        correction = root - fibers[:, 0, :]
        fibers += correction[:, None, :] * (1-u)[None, :, None]**2
        fibers[:, 0, :] = root
        is_streak = (lock_index == 4) & (np.arange(fibers_per_lock) % 10 == 0)
        dark = rng.integers(9, 19, fibers_per_lock)
        shade = rng.uniform(.72, 1.12, fibers_per_lock)
        # A narrow tangent highlight gives the near-black fibers depth without
        # lifting the overall mass into brown.
        base = np.column_stack((dark, dark + rng.integers(0, 4, fibers_per_lock), dark + rng.integers(1, 7, fibers_per_lock))).astype(float)
        base *= shade[:, None]
        base[:, 0] += 4.5; base[:, 1] += 5.; base[:, 2] += 7.
        base[is_streak] = [123, 49, 22]
        strands.append(fibers.astype(np.float32))
        colors.append(np.rint(base).clip(0, 255).astype(np.uint8))
        orange.append(is_streak)
        used_ids.append(scalp_ids[pick])
        widths.append(rng.uniform(.45, .95, fibers_per_lock).astype(np.float32))
    return {'points': np.concatenate(strands), 'colors': np.concatenate(colors),
            'orange': np.concatenate(orange), 'scalp_ids': np.concatenate(used_ids),
            'width': np.concatenate(widths)}


@njit(cache=False)
def _raster_lines(rgb, depth, xy, z, color, radius):
    h, w = depth.shape
    for i in range(xy.shape[0]):
        for j in range(xy.shape[1] - 1):
            x0, y0 = xy[i, j, 0], xy[i, j, 1]
            x1, y1 = xy[i, j+1, 0], xy[i, j+1, 1]
            steps = max(1, int(max(abs(x1-x0), abs(y1-y0)) * 1.5) + 1)
            for k in range(steps + 1):
                t = k / steps
                x = int(np.rint(x0 + (x1-x0)*t))
                y = int(np.rint(y0 + (y1-y0)*t))
                zz = z[i, j] + (z[i, j+1]-z[i, j])*t
                for dy in range(-radius, radius+1):
                    py = y + dy
                    if py < 0 or py >= h: continue
                    for dx in range(-radius, radius+1):
                        px = x + dx
                        if px < 0 or px >= w: continue
                        old = depth[py, px]
                        if not np.isfinite(old) or zz > old:
                            depth[py, px] = zz
                            # Subtle strand-position modulation retains a fine
                            # reflected ribbon rather than flat uniform color.
                            glint = 1.0 + 0.10 * np.sin(j * 0.37 + i * 0.19)
                            for c in range(3):
                                rgb[py, px, c] = min(255, int(color[i, c] * glint))


def draw(rgb: np.ndarray, depth: np.ndarray, cam: np.ndarray,
         strands: np.ndarray | None = None, colors: np.ndarray | None = None,
         radius: int = 0) -> np.ndarray:
    """Draw hair and return a fresh RGB uint8 image; depth is NaN when uncovered.

    ``cam`` is the renderer's 4x3 affine transform: world points map as
    ``v @ cam[:3] + cam[3]``; columns are pixel x, pixel y (down), and depth.
    Larger depth is closer to the viewer, and empty background depth is NaN.
    """
    rgb, depth, cam = np.asarray(rgb), np.asarray(depth), np.asarray(cam, dtype=np.float64)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('rgb must be HxWx3 uint8')
    if depth.shape != rgb.shape[:2] or not np.issubdtype(depth.dtype, np.number):
        raise ValueError('depth must be numeric HxW')
    if cam.shape != (4, 3) or not np.isfinite(cam).all():
        raise ValueError('cam must be finite 4x3')
    if not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError('radius must be a nonnegative integer')
    if strands is None:
        hair = build_hair()
        strands, colors = hair['points'], hair['colors']
    strands = np.asarray(strands, dtype=np.float32)
    colors = np.asarray(colors)
    if strands.ndim != 3 or strands.shape[2] != 3 or strands.shape[1] < 2 or not np.isfinite(strands).all():
        raise ValueError('strands must have shape (N, samples>=2, 3) and be finite')
    if colors.shape != (len(strands), 3) or colors.dtype != np.uint8:
        raise ValueError('colors must have shape (N, 3) uint8')
    out = rgb.copy()
    zbuf = depth.astype(np.float32, copy=True)
    h, w = depth.shape
    # The camera is the renderer's affine row transform: x/y are already
    # pixel coordinates and z is positive depth, with NaN in depth for empty pixels.
    projected3 = strands.astype(np.float64) @ cam[:3] + cam[3]
    projected = projected3[..., :2]
    z = projected3[..., 2]
    _raster_lines(out, zbuf, projected, z, colors, int(radius))
    return out
