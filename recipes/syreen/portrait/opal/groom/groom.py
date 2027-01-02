"""Reusable strand groom and deterministic z-buffer line compositor."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
STRANDS_PATH = ROOT / "strands.npz"


def load_groom(path=STRANDS_PATH):
    """Load reusable 3D strand arrays in millimetres."""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def build_groom(count=36000, seed=314159):
    """Make fine, swept waves around the reclining head, in world mm."""
    rng = np.random.default_rng(seed)
    # The day-bed rig's c_head landmark anchors a scalp-sized ellipsoid. Hair
    # roots cover the crown and temples, not the face or the neck.
    center = np.array([487.7, 179.6, 78.4], dtype=np.float32)
    theta = rng.uniform(-0.03, np.pi + 0.03, count)
    phi = rng.uniform(0, 2 * np.pi, count)
    # Ellipsoid's long axis follows the reclining body toward the hip (-X).
    rx, ry, rz = 48.0, 67.0, 47.0
    crown = np.cos(theta) > -0.26
    theta = np.where(crown, theta, rng.uniform(0.0, np.pi * .72, count))
    normal = np.stack((np.sin(theta) * np.cos(phi),
                       np.sin(theta) * np.sin(phi), np.cos(theta)), axis=1)
    # Keep the face/front and underside open; roots sit on upper and posterior scalp.
    posterior = np.cos(phi) < 0.94
    normal[:, 0] = np.where(posterior, normal[:, 0], -np.abs(normal[:, 0]) * .8)
    normal = _unit(normal)
    surface = center + normal * np.array([rx, ry, rz], dtype=np.float32)

    points = np.empty((count, 30, 3), dtype=np.float32)
    u = np.linspace(0, 1, 30, dtype=np.float32)[None, :]
    widths = rng.uniform(.075, .13, count).astype(np.float32)
    phases = rng.uniform(0, 2 * np.pi, count)
    lengths = rng.normal(340, 32, count).clip(260, 410).astype(np.float32)
    # Temple and crown fullness with natural density variation.
    fullness = 1.0 + .20 * np.maximum(0, normal[:, 2]) + .14 * np.abs(normal[:, 1])
    lengths *= fullness.astype(np.float32)
    # Backward flow over the reclining back, with broad irregular S waves.
    flow = np.stack((-np.full(count, .91),
                     .19 * normal[:, 1] + .20 * np.sin(phi),
                     -.12 + .25 * normal[:, 2]), axis=1).astype(np.float32)
    flow = _unit(flow)
    side = _unit(np.cross(flow, np.array([0, 0, 1], dtype=np.float32)))
    lift = (5.0 + 9.0 * np.maximum(0, normal[:, 2]) +
            3.0 * np.abs(normal[:, 1])).astype(np.float32)
    wave_amp = rng.uniform(5.0, 9.0, count).astype(np.float32)
    end = surface[:, None, :] + flow[:, None, :] * (lengths[:, None, None] * u[:, :, None])
    wave = np.sin(u * (2.0 * np.pi * (1.15 + .18 * np.sin(phases))[:, None]) + phases[:, None])
    wave += .23 * np.sin(u * 5.1 - phases[:, None] * .61)
    end += side[:, None, :] * (wave * wave_amp[:, None] * np.sin(np.pi * u))[:, :, None]
    end[:, :, 2] += lift[:, None] * np.sin(np.pi * u) + 2.2 * u * u
    # Thin strays fan gently at the ends rather than forming a solid mass.
    end[:, :, 1] += (rng.normal(0, 1.5, count)[:, None] * u +
                     np.sin(phases[:, None] + 4 * u) * 1.8 * u)
    end[:, 0] = surface

    # One narrow, continuous burnt-orange lock on anatomical right, which is
    # viewer-left in a frontal view. It follows the same wave field as the dark hair.
    right = normal[:, 0] > .18
    streak = right & (np.abs(normal[:, 1] - .28) < .16) & (normal[:, 2] > -.15)
    if np.count_nonzero(streak) < 300:
        streak = right & (np.abs(normal[:, 1] + .12) < .18) & (normal[:, 2] > -.2)
    # Restrict a coherent scalp ribbon by azimuth, then keep its count meaningful.
    colors = np.empty((count, 3), dtype=np.uint8)
    dark = rng.integers(17, 29, (count, 1), dtype=np.uint8)
    colors[:] = np.concatenate((dark, (dark * .88).astype(np.uint8), (dark * .78).astype(np.uint8)), axis=1)
    # Reuse the Commander fiber shader for fine strand-to-strand reflected light.
    import sys
    tools = ROOT.parents[4] / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    from human_face.fiber_light import fibers
    from human_face.scalp import ORIGIN
    local = end - center + ORIGIN.astype(np.float32)
    shader_hair = {
        "lift": np.broadcast_to(lift[:, None], (count, 30)),
        "bc": rng.uniform(0, 1, (count, 3)).astype(np.float32),
        "shade": rng.uniform(.76, 1.12, count).astype(np.float32),
        "width": widths,
        "silver": np.zeros(count, dtype=bool),
    }
    reflected, _ = fibers(local, shader_hair, 0.0, 1.0)
    factor = np.clip(np.mean(reflected[:, 4:-4, :], axis=(1, 2)) / 44.0, .48, 1.42)
    colors[:] = np.clip(colors.astype(np.float32) * factor[:, None], 0, 255).astype(np.uint8)
    colors[streak] = np.array([143, 61, 24], dtype=np.uint8)
    # Soft, sparse warm reflected fibers keep the orange lock integrated.
    return {"points": end.astype(np.float32), "width": widths, "colors": colors,
            "orange": streak, "root": surface.astype(np.float32),
            "length": lengths, "lift": lift}


def draw(rgb, depth, cam, strands=None, colors=None, radius=0):
    """Rasterize strands onto copies of ``rgb`` and ``depth``.

    ``cam`` is a 4x3 row camera: pixel-scaled right, pixel-scaled up, unit
    forward, and world-space position, in that order. The position maps to the
    image center. Larger forward depth wins. Right/up row magnitudes set px/mm.
    Returns ``(rgb_copy, depth_copy)``. RGB must be uint8 and depth numeric mm.
    """
    rgb = np.asarray(rgb)
    depth = np.asarray(depth)
    cam = np.asarray(cam, dtype=np.float64)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must be an HxWx3 uint8 array")
    if depth.shape != rgb.shape[:2] or not np.issubdtype(depth.dtype, np.number):
        raise ValueError("depth must be a numeric HxW array")
    if cam.shape != (4, 3) or not np.isfinite(cam).all():
        raise ValueError("cam must be a finite 4x3 row camera")
    if not isinstance(radius, (int, np.integer)) or radius < 0:
        raise ValueError("radius must be a nonnegative integer")
    if strands is None:
        hair = load_groom()
        strands = hair["points"]
        if colors is None:
            colors = hair["colors"]
    strands = np.asarray(strands, dtype=np.float32)
    if strands.ndim != 3 or strands.shape[2] != 3 or strands.shape[1] < 2 or not np.isfinite(strands).all():
        raise ValueError("strands must have shape (N, samples>=2, 3) and be finite")
    if colors is None:
        raise ValueError("colors are required for explicit strands")
    colors = np.asarray(colors)
    if colors.shape != (len(strands), 3) or colors.dtype != np.uint8:
        raise ValueError("colors must have shape (N, 3) and dtype uint8")
    out_rgb, out_depth = rgb.copy(), depth.copy()
    right, up, forward, position = cam
    h, w = depth.shape
    for i, strand in enumerate(strands):
        local = strand - position
        xy = np.column_stack((local @ right + w * .5, h * .5 - local @ up))
        z = local @ forward
        for j in range(len(strand) - 1):
            a, b = xy[j], xy[j + 1]
            steps = max(1, int(np.ceil(np.max(np.abs(b - a)) * 1.5)))
            t = np.linspace(0, 1, steps + 1)
            px = np.rint(a[0] + (b[0] - a[0]) * t).astype(int)
            py = np.rint(a[1] + (b[1] - a[1]) * t).astype(int)
            pz = z[j] + (z[j + 1] - z[j]) * t
            for x, y, zz in zip(px, py, pz):
                if not (0 <= x < w and 0 <= y < h):
                    continue
                for oy in range(-radius, radius + 1):
                    for ox in range(-radius, radius + 1):
                        xx, yy = x + ox, y + oy
                        if 0 <= xx < w and 0 <= yy < h and zz > out_depth[yy, xx]:
                            out_depth[yy, xx] = zz
                            out_rgb[yy, xx] = colors[i]
    return out_rgb, out_depth
