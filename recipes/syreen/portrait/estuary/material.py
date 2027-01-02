"""UV-space replacement for the painted dental patch in Talana's face shading."""

from __future__ import annotations

import numpy as np


# UV bounds are normalized atlas coordinates. The patch follows the dental mark,
# with a soft falloff so the surrounding painted lip texture remains continuous.
UV_BOUNDS = (0.25, 0.25, 0.75, 0.75)


def paint_uv(texture: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    """Replace the UV patch with graded lip, seam and highlight colors."""
    if texture.ndim != 3 or texture.shape[2] not in (3, 4):
        raise ValueError("face texture must be RGB or RGBA")
    u0, v0, u1, v1 = bounds
    if not (0 <= u0 < u1 <= 1 and 0 <= v0 < v1 <= 1):
        raise ValueError("UV bounds must be an increasing rectangle in [0, 1]")
    result = texture.copy()
    h, w = texture.shape[:2]
    x0, x1 = round(u0 * w), round(u1 * w)
    y0, y1 = round(v0 * h), round(v1 * h)
    yy, xx = np.mgrid[0:y1-y0, 0:x1-x0]
    x = xx / max(x1 - x0 - 1, 1)
    y = yy / max(y1 - y0 - 1, 1)
    edge = np.minimum.reduce((x, 1 - x, y, 1 - y))
    coverage = np.clip(edge / 0.10, 0, 1)
    seam = np.exp(-((y - 0.53) / 0.045) ** 2) * (1 - np.abs(2*x-1) ** 3)
    highlight = np.exp(-((y - 0.25) / 0.055) ** 2) * (1 - np.abs(2*x-1))
    color = np.empty((y1-y0, x1-x0, 3), dtype=np.float32)
    color[:] = (139, 67, 87)
    color += (1-y)[..., None] * np.array((35, 31, 37), dtype=np.float32)
    color -= seam[..., None] * np.array((68, 42, 48), dtype=np.float32)
    color += highlight[..., None] * np.array((36, 26, 31), dtype=np.float32)
    source = result[y0:y1, x0:x1, :3].astype(np.float32)
    mix = coverage[..., None]
    result[y0:y1, x0:x1, :3] = np.clip(source * (1-mix) + color * mix, 0, 255).astype(texture.dtype)
    return result


def closed_atlas(source):
    # Dental margins traced in the supplied 1306 x 1204 albedo. Keep the lip
    # texture, including its highlights, on both sides of the new seam.
    import cv2
    from scipy.interpolate import PchipInterpolator
    if source.shape != (1204,1306,4):
        raise ValueError('unexpected face atlas')
    x = np.array([180,220,260,320,380,440,520,580,630,670,700])/2+553
    top = np.array([267,280,281,270,261,256,244,239,228,211,195])/2+610
    bottom = np.array([267,287,300,307,315,320,304,286,258,218,195])/2+610
    y,u = np.mgrid[681:839,635:911].astype('f')
    q = np.clip(u,x[0],x[-1]); t=PchipInterpolator(x,top)(q); b=PchipInterpolator(x,bottom)(q)
    fade = np.clip(np.minimum(u-x[0],x[-1]-u)/19,0,1)
    center = t*.59+b*.41
    distance = y-center
    edge = np.where(distance<0,t-1.6,b+1.6)
    mapped = y+(edge-center)*np.clip(1-abs(distance)/46,0,1)
    patch = cv2.remap(source,u,mapped.astype('f'),cv2.INTER_LINEAR)
    seam = np.exp(-.5*(distance/2.55)**2)
    patch[:,:,:3] *= 1-.56*seam[...,None]
    result=source.copy(); region=result[681:839,635:911,:3]
    region += (patch[:,:,:3]-region)*fade[...,None]
    return result


def install():
    return paint_uv


def render(a, i):
    # Bind the material only while rasterizing this pose. The renderer still
    # interpolates the rig's UVs at each fragment of the moving 3D surface.
    import tidal.render as tidal_render
    weight = np.clip(float(a['aperture'][i]) / .28, 0, 1)
    if weight >= 1 or not hasattr(tidal_render, 'show'):
        return tidal_render.render(a,i)
    still = tidal_render.show.r.paint.still
    original = still.portrait_texture
    source = original(); closed = closed_atlas(source)
    crop = np.s_[681:839,635:911,:3]
    closed[crop] += (source[crop]-closed[crop]) * (weight*weight*(3-2*weight))
    try:
        still.portrait_texture = lambda: closed
        return tidal_render.render(a,i)
    finally:
        still.portrait_texture = original
