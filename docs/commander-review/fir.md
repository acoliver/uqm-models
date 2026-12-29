# Fir static portrait review

The [current speaking result](station.md) is Tern in the station uniform with folded arms. Fir and Cypress are earlier static portrait studies. Their matched review gallery and regional maps are workstation-only and are not included in this checkout; this page retains their evidence and methods.

## Evidence and limits

The source portrait is frontal. Side and rear forms are inferred and carry low authority. The [landmark method](landmarks.md) explains iris registration, hand-marked points and sensitivity limits. A measured difference describes the image pair without establishing anatomical truth.

Two blind reviewers narrowly preferred Cypress to private Elder. Elder felt calmer, with a softened ear and dark temple. In a fresh randomized Fir versus Cypress review, the expression reviewer narrowly favored Fir's attentive eyes and lifted mouth in pose. Likeness was nearly tied. The structural reviewer preferred Fir's ear and rear hair continuity, while skull and jaw were tied.

Both reviewers reported substantial resemblance. The structural reviewer still saw a dark sideburn. The expression reviewer saw a heavy-looking chin. Both wanted more lift and separation in the waves above the forehead. Those observations remain useful targets for later studies.

| Iris-registered measure | Drawing | Cypress | Fir |
|---|---:|---:|---:|
| Aperture, px | 8.06 | 7.10 | 7.53 |
| Mouth corner lift, px | 1.04 | -0.13 | 0.87 |
| Median landmark error, drawing px | n/a | 1.15 | 1.37 |

The values compare one drawing with two renders under the same registration. Fir moves closer on aperture and mouth lift; Cypress has the lower median landmark error. Across the 49 [framing combinations](landmarks.md#cypress-sensitivity-check), Fir minus drawing ranged from −0.57 to +0.28 px for opening and −0.24 to +0.45 px for lift. Both cross zero. The median error covers all 478 landmarks and cannot measure warmth.

## Ear and rear transition

The tested ear height is 62.48 mm, with 3.98 mm upper retreat. In the held pose, lifting the attachment increased local vertical separation at the cheek bridge from 1.91 to 2.10 mm. The nominal attachment-to-tip drop grew from 4.94 to 5.99 mm. These values distinguish the local bridge from the broader attachment parameter; they describe the tested geometry rather than a universal target.

The reusable portrait workflow keeps pinna shape, expression, forelock placement, fold lighting and temple-to-rear transition independently adjustable. Recovery anchors: `83b43c7` and `50ea0d6` for pinna; `1d71fd0` for Portrait expression opt-in; `37bfc91` for forelock versus temple; `e98ac55` for bounded fold lighting; `556d62b` for temple widths and the overlapping rear tangent field.

For the fitted head, pass `expression=orbit_material.COMMANDER_EXPRESSION` to [Portrait](../../tools/human_face/orbit_material.py). Its default is neutral. Hold the surface fixed and vary aperture, inner brow, mouth corners, under-eye color and chin shading separately. These controls change registered sampling and shading. They leave the mesh and central lip seam in place.

[Hair border flow](../../tools/human_face/hair_border.py) tapers the upper sideburn independently of the [returning front wave](../../tools/human_face/swept_hair.py). The first taper reached too high. A test at 1690 mm now protects the upper roll. Another test covers the vertical patch above the nape: at root heights 1595, 1605 and 1615 mm, median lateral travel changed from −0.13, −0.25 and +0.40 mm in Elder to −5.20, −4.98 and −4.05 mm in Fir. Samples use ±5 mm bands, |x| < 28 mm and z < −37 mm. The arc follows the skull and blends into a shorter, staggered edge.

## Repeatable method

1. Start from the same frontal source crop and fixed render conditions. Keep uncertain profile and rear judgments separate from frontal evidence.
2. Iris-register each render to the drawing, then report aperture, mouth lift and median landmark error in drawing pixels. Record the image inputs and annotation file with the result. See the [landmark procedure](landmarks.md).
3. Compare randomized, blinded stills before discussing which candidate seems preferable. Keep expression and structural judgments distinct, then record where reviewers agree and differ.
4. Inspect the ear in frontal and three-quarter views. Measure actual local bridge positions and the upper rim separately from nominal attachment controls. Check rear hair continuity against the head silhouette.
5. Run geometry audits and the exact still replay after any change. Use the same protected Carriage pose as a regression reference.

## Regression checks

Fir passed 141 portable tests and 22 fitted tests. It covered 95,915 fibers with zero centerline hits. All 1,160 nonroot samples cleared the mesh after subtracting the strand radius. The smallest observed margin was 0.1165 mm. Sampling was limited, so these results support the audited configurations only.

Both geometry audits passed. The exact six-still replay matched, and protected Carriage pose RGB remained unchanged. See the [fitting guide](fitting.md) for the mesh and contact checks. Relevant tests include [pinna](../../tests/test_pinna.py), [portrait fit](../../tests/test_portrait_fit.py), [expression](../../tests/test_expression.py), [rear transition](../../tests/test_rear_transition.py), and [fold lighting](../../tests/test_fold_light.py). Review the corresponding controls alongside their tests before changing a parameter.

This page documents static portrait evidence and geometry checks. It makes no claim about speech, motion performance or export behavior.

<a name="fir-regional-comparisons"></a>

## Historical Fir regional comparisons

Interactive brow, cheek, chin and inferred-profile maps were served from a workstation and are not included in this checkout. The [landmark procedure](landmarks.md) describes the checked-in registration inputs.

Use the two commands in [landmarks](landmarks.md) with Fir PNGs from the matched review and fresh output filenames. For the front use `--name Fir --annotations docs/commander-review/fir-front.json --sampling docs/commander-review/fir-sections.json`. For the side use `docs/commander-review/fir-profile.json` and `--name Fir`. The command-line sampling option uses OpenCV. Use the same detector and image sizes. Only the iris centers drive the front fit. Ten diamonds estimate visible contours and shading, including a very faint chin center. The 83 side pairs use the visible iris and mouth corner. Zoom keeps the same fit. Color switches the display only. Clean comparison hides the marks.

Turn on **Samples** to outline 5 × 5 patches at drawing scale. Yellow minus purple measures local contrast. Values average per-pixel CIELAB from sRGB under D65 after bicubic registration. L* is lightness, a* increases toward red. Left and right are viewer-relative. Lighting, pigment and painted details all contribute.

| Contrast | Drawing L* | Fir L* | Drawing a* | Fir a* |
|---|---:|---:|---:|---:|
| Left brow minus forehead | -38.8 | -54.8 | -14.9 | -11.0 |
| Right brow minus forehead | -33.3 | -40.8 | -19.6 | -12.4 |
| Right lower lid minus skin below | -2.5 | -16.8 | -2.3 | -4.0 |
| Left upper minus lower cheek | -0.2 | +14.3 | -1.6 | +3.2 |
| Right upper minus lower cheek | -6.2 | +8.1 | -2.7 | +5.4 |
| Chin center minus flanks | -11.6 | -2.5 | -5.7 | -1.4 |

The brow crest to inner dark tip drops about 8/9 px in the drawing and 13/13 in Fir. These are hand estimates of the dark shapes. The detected brow line sits higher overall. Separate the pointed inner shadow from actual hair thickness. Preserve the skin palette while testing the lid shadow and adjacent cheek highlight separately.

At rows 230, 240, 250 and 256 the detected oval spans 113.4, 95.8, 71.8 and 53.1 px in the drawing versus 111.9, 95.8, 72.2 and 53.0 in Fir. The painted chin narrows around a divided highlight. Test a shallow cleft and paired mentalis planes before changing jaw width. The inferred side suggests 18 guide pixels forward from the fold to the chin versus 19.3 in Fir. Varying only the two anchors by ±2 native pixels in both images gave 18.0 to 20.5 for Fir (5th to 95th percentiles, 10,000 uniform draws, seed 37). Guide interpretation and tracing uncertainty remain separate. A single side silhouette cannot establish a central cleft.
