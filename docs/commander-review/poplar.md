# Poplar: the wave and half-smile

The [current speaking result](station.md) is Tern in the station uniform with folded arms. Poplar's six-view and hair galleries are workstation-only and are not included in this checkout. Continue to the [Larch baseline](larch.md).

The painting groups fine strokes along broad arcs. Larch has individually visible strands, but their reflections often break across those arcs. Poplar gives neighboring fibers a common path and reflection, then varies the bend and the point where each subgroup catches the light. The descending fringe retains its independent return.

## Read the wave at drawing scale

Use `landmark_report.registered` at zoom 1 on a 263 × 305 canvas. Hold the two-iris Larch transform fixed for the comparison. Pass the RGB image and a boolean PIL polygon mask to `lock_readback.measure`. Vertices in drawing pixels: `(55,78) (72,58) (92,40) (116,31) (154,30) (177,38) (194,56) (206,77) (180,64) (146,62) (113,63) (90,69) (70,80)`. Exclude the outline and background from texture estimates.

| Front | Fine | Locks | Mass | Local coherence | Axial spread |
|---|---:|---:|---:|---:|---:|
| Artwork | 6.22 | 5.94 | 4.71 | .641 | 38.9° |
| Larch | 3.47 | 2.57 | 2.15 | .615 | 43.0° |
| Poplar | 5.46 | 4.40 | 3.05 | .628 | 57.8° |

The first three columns give RMS luminance contrast × 255 for differences between masked Gaussian blurs at 0.5, 1.4, 4 and 9 px. Poplar’s own iris registration gives 5.38, 4.43 and 2.99. The high spread and glossy parallel ridges in profile remain visible drawbacks. Check the silhouette separately: `crest(mask, 3)` uses three consecutive foreground pixels, ignoring isolated flyaways. With maximum absolute RGB distance from (13,16,21) above 7, the fixed-registration edge at x=180 rose from y=41 to 35. The dark fringe count stayed at 87.

## Selection and recovery

Maple reached 6.05 lock contrast but erased the lower curl and failed five fitted checks. Nutmeg restored its path but lit the fringe too strongly (67 dark pixels). Oak protected the fringe. Both reviewers preferred Oak’s wave to Larch’s, but split on overall appeal. The extra face light made little difference to expression, so Poplar uses Larch lighting. These controls are recoverable at `a212249` (readback), `5c6706b` (Oak), `b13640c` (width) and `f2eebe0` (Poplar). Some private intermediate scripts and logs were lost; the selected render used a fresh driver and frozen sources.

Starting with Larch, set `expression=replace(COMMANDER_EXPRESSION, engagement=1.)` in the portrait material, keeping `portrait_light=0.`. This shifts the registered outer mouth and lower lids asymmetrically. Mean detected mouth-corner lift rose from 1.10 to 1.63 drawing px (artwork 1.04). The central seam, brow and iris test crops stayed pixel-identical. Use `swept_hair.style(mesh, ear=pinna.DEFAULT, guides=lock_flow.COMMANDER)` and apply `lock_flow.light(camera_points, hair['points'], colors, lock_flow.COMMANDER)` to the original fiber colors before rasterization. Keep the returned radii. Omitting the guides, reflection and engagement recovers Larch.

Both independent reviewers chose anonymous 02 (Poplar) over 01 (Larch) in batch `9F4B35123A79024B`. Both inspected native front and pose before the guide. They saw a more engaging, wry expression and a stronger lifted wave at pose scale. One preferred Larch’s mouth for strict fidelity. Both flagged glossy profile ridges. The combined review cannot attribute preference to a single control.

## Verification

193 portable and 20 fitted tests passed. The two historical r4 color tests remain outside that count. Mesh and six bare depth buffers match Larch; the protected posed frame, contact (0.003093 mm), eight groom arrays and six rendered stills passed replay. A tip in Oak also present in Larch had a sampled gap of −0.005327 mm. Guided grooming now caps stored width against triangle clearance at all 29 post-root stations. Poplar has 95,740 strands. Independent checks on 40 shafts found no crossings or inward departures and no negative gaps among 1,160 radius samples (minimum 0.105935 mm). This leaves continuous clearance between samples and animation untested.

SHA-256 front `87c854bc29dde2590ae3a74a99f141aa31356785e53d0aa5db65f87694112111`; groom archive `0db41f29b48514d9583b6b23680c5a3455af6e5c016fba37fcac24d68e901786`. The five blinded views match the gallery pixels. Desktop and mobile layouts were checked at 1360 and 390 px. The HTML and 13 PNGs matched on Linux and the Mac.
