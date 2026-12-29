# Larch static portrait review

The [current speaking result](station.md) is Tern in the station uniform with folded arms. The Drawing/Fir/Larch comparison gallery is workstation-only and is not included in this checkout. The checked-in [Fir diagnostics](fir.md#fir-regional-comparisons) retain the relevant written evidence.

Larch keeps Fir’s expression controls, mesh, groom and cameras. The whole-pose comparison was decisive: a faint smile reads more clearly when the brow has some texture and the cheeks cast less shadow. The frontal artwork anchors the comparison. The side guide is inferred and cannot establish a central cleft.

## Reproduce the material

Use the [Fir setup](fir.md) with `COMMANDER_EXPRESSION`. From `9a97a09`, apply this change before rendering **all** cameras, including the bare passes:

```python
from dataclasses import replace
from human_face import mentalis, orbital_planes

larch = replace(fir, chin=mentalis.COMMANDER, planes=orbital_planes.COMMANDER, grain=1.)
```

- [Orbital planes](../../tools/human_face/orbital_planes.py) independently adjust brow sampling and contrast, lower-lid fill and the cheek highlight/shadow transition. The stronger fill on the viewer’s right is calibrated for this light. Recheck both sides under a new key.
- [Chin relief](../../tools/human_face/mentalis.py) uses paired lobes, a central depression and taper. The [mentalis anatomy reference](https://doi.org/10.5115/acb.22.266) informs the paired structure. The amplitudes are artistic controls. The field tilts normals and attenuates light in the cleft. Vertex positions, depth and silhouette stay fixed.
- [Portrait grain](../../tools/human_face/portrait_grain.py) recovers detail from the registered artwork around the eyes and adds short model-space beard strokes. The color palette stays fixed. Mean RGB change in the native front crop x=238:563, y=254:657 was +0.47, +0.37, +0.32 on a 255 scale.

## Compare the same regions

Repeat the [front registration](landmarks.md) on each native image, fitting only the iris centers. Pass `--sampling docs/commander-review/fir-sections.json` for both. Omit Fir’s manual annotations for Larch. These are local 5 × 5 CIELAB differences at drawing scale. Positive a* means redder than adjacent skin. Left and right are viewer-relative.

| Region and channel | Drawing | Fir | Larch |
|---|---:|---:|---:|
| Left / right brow minus forehead, L* | −38.8 / −33.3 | −54.8 / −40.8 | −52.7 / −41.0 |
| Left / right lower lid minus skin below, L* | −10.0 / −2.5 | −13.3 / −16.8 | −7.1 / −5.9 |
| Left / right upper minus lower cheek, L* | −0.2 / −6.2 | +14.3 / +8.1 | +5.3 / +2.1 |
| Left / right upper minus lower cheek, a* | −1.6 / −2.7 | +3.2 / +5.4 | −0.8 / +1.5 |
| Chin center minus flanks, L* | −11.6 | −2.5 | −10.5 |

The brow is still darker and the cheek gradient still brighter than the painting. Holding the Fir transform fixed gives Larch cheek L* +5.16 / +2.57 and chin −10.27. The mouth crop x=340:455, y=511:554 matches Fir pixel for pixel. A small shift in detected mouth lift illustrates detector sensitivity.

## Selection and verification

Each round used two fresh blind reviews against Fir. Both reviewers preferred Fir to Hazel (worried) and to Juniper (lost some ruggedness). Both preferred Kestrel but flagged regular stubble. Larch varies stroke phase and length and protects the upper lip. Both final reviewers preferred Larch, describing the gaze as composed and approachable. Stubble still looks somewhat uniform in profile, the nose catches a bright streak, and some weathered cheek detail was lost. These judgments concern still images only.

- Rebuilding Fir recovered the recorded mesh, strand package and all six PNGs exactly. The older private archive remains incomplete. The new controls default to zero; all four original frontal, turn, profile and pose RGB/depth buffers reproduced exactly with Fir settings.
- Larch passed 165 portable and 20 fitted tests. Two older orbital color tests require the missing `r4/bare-front.png`. Direct brow, eye and lip contrast and red-blue limits against the artwork passed. The historical clipping comparison remains unverified.
- Both mesh audits passed. Contact stayed at 0.00309 mm. All eight groom arrays, all six depth buffers, rear RGB and protected pose pixels matched Fir. The full replay matched. Independent checks found zero crossings among 40 sampled shafts and no negative gaps among 1,160 finite-radius samples (minimum 0.1165 mm).
- Mesh SHA-256 `91caa6e845aed4592f69d1d2c6fe9a07f283df963a0cca6e301d4871c9505ada`; Larch front `9c0398842c188b5e56add562bcb088c261b2dc2073f5122213bed1b791b31c83`. The gallery’s five blind-review views per version matched the anonymous review pixels. All 14 gallery files matched the Mac receipt.
