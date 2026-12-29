# Rowan: temple continuity and rugged likeness

The [current speaking result](station.md) is Tern in the station uniform with folded arms. Rowan is an earlier static portrait study. Its six-view workstation gallery is not included in this checkout. Continue to the [Poplar comparison](poplar.md).

Rowan restores the viewer-right temple and widens the lower cheeks while preserving Poplar’s half-smile. Starting from [Poplar](poplar.md), use `replace(facial_planes.COMMANDER, cheek_breadth=3.45, cheek_taper=8.4)` and set `Portrait.weathering` to 1. The face controls are in `7c515c9`.

## Hair and face readback

Poplar’s last guide collided with the scalp on **304 of 356** exact Larch roots in the temple region (42.5 < x < 52.5, 1660 < y < 1698, z > 72 mm). Those 304 roots were missing. Replaying the revised curve at full strength on those same roots produced **zero collisions**. In supersampled front rows 218:248, columns 783:816, mean depth-tested fiber alpha is **0.8965** for Larch, **0.0705** for Poplar and **0.9182** for Rowan.

Change `e3d849e` adds an outward return and broken highlights. For each crossing, the groom retries the entire path at .5, .25, .125 and 0 of the guided displacement from the pre-comb path. It keeps the first safe path, rejects any strand still crossing and retains the width cap. The fixed Larch polygon lock RMS contrast ×255 drops from **4.40 to 4.08** (drawing: 5.94), and dark fringe pixels fall from **87 to 79**.

Align each face by its two iris centers. Interpolate each side of the full landmark oval at fixed drawing heights. These are projected widths in drawing pixels.

| Row | Drawing | Poplar | Rowan |
|---:|---:|---:|---:|
| 195 | 140.80 | 134.00 | 136.87 |
| 230 | 113.39 | 110.86 | 112.74 |
| 250 | 71.84 | 71.22 | 71.87 |

Two new blind reviewers narrowly chose Rowan over Poplar for temple continuity and rugged likeness; one emphasized warmth. Two earlier reviewers narrowly preferred Quince to Poplar, but found its stretched whiskers distracting. Rowan uses shorter wrapping strokes and dimmer mouth-side hairs. Some wiry hairs and slightly glassy eyes remain.

## Verification

**206 portable and 20 fitted tests passed.** Two historical r4 clipping tests were excluded because their fixture is missing. Rowan has **96,003 hairs**. All six views replayed exactly. The centerline check found zero scalp intersections. An independent check of 40 shafts agreed. Minimum clearance after subtracting the tapered radius was **0.241047 mm** across 1,160 samples. Tested iris, brow, central seam and protected pose pixels are unchanged. This is a static review only.

SHA-256 mesh `94a10e9d74dc17886aa3cd442a7d504e3e78a3c1a3292bd92df3409987e80230`; groom package `3e55d8edd9fd25a69d857b61f2914b69b188033454eb565580e2a88f075b9866`; front `f94bc24ce9f2e3033a7328116ab6dd8c200bf91a431df91278f3d12c59cdae66`.
