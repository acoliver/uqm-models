# Tern: a clearer gaze and a shorter return curl

[Watch Tern in uniform](station.md) in two matched speech clips and the complete station reel.

[Painting, Rowan and Tern](http://127.0.0.1:18742/commander-tern/index.html) · [Eyes](http://127.0.0.1:18742/commander-tern/index.html#eyes) · [Forelock](http://127.0.0.1:18742/commander-tern/index.html#wave) · [Neck](http://127.0.0.1:18742/commander-tern/index.html#neck)

Both blind reviewers narrowly preferred Tern to [Rowan](rowan.md). They saw a gentler gaze, a more distinctive curved forelock and a smoother neck outline. The painting still has more expressive asymmetry and livelier highlights. The jaw meets the throat abruptly in profile.

## Lower lid against nearby cheek

Hold Rowan’s two-iris registration fixed for both renders. At drawing resolution (263 × 305), sample 11 columns centered on x=99 and 165. Average three rows from y=151 and 150 respectively, then subtract eight cheek rows starting 12 pixels below each sample. Convert sRGB to D65 CIELAB before averaging. Negative a* differences mean the lid is less red than the cheek. Left and right follow the viewer.

| Rim minus cheek | Painting | Rowan | Tern |
|---|---:|---:|---:|
| Left a* | -2.97 | +0.97 | -3.10 |
| Right a* | -5.63 | +2.19 | -4.17 |
| Left L* | -4.54 | -4.88 | -4.68 |
| Right L* | +0.49 | -4.17 | -3.25 |

Shifting the rim sample up or down one row leaves both Tern a* differences negative. The right lid remains darker than the painting. The first trial corrected the color but left L* differences of -7.47 and -7.99. Tern adds separate reflected light below the lids. Start from Rowan’s material with `Portrait(daylight=daylight.COMMANDER, ...)` (`e99c262`). Adjust `Light.rim`, `fill` and `gaze` independently. The front mouth seam crop (x 387:413, y 519:547) stayed pixel-identical to Rowan.

## Curl and neck

Use `lock_flow.COMMANDER` and `replace(cervical.COMMANDER, lower_neck_relief=1.85)` from `af8254a`. The descending strands bypass the comb applied to the raised roll. Group their natural tips into three returns, stagger the ends and draw them back toward the forehead. The first trial projected too far in profile. Dark fringe pixels (front red < 83, y 205:220, x 250:320) went from 79 in Rowan to 338 in that trial and 158 in Tern. Depth-tested mean alpha over the repaired temple stayed at 0.9183 versus Rowan’s 0.9182.

The neck bulge was visible in neutral and held clay. Restrict relief to the existing lateral field between model heights 1504 and 1540 mm. After relaxation the largest displacement from Rowan was 1.42 mm neutral and 1.41 mm held. The viewer-right contour at front row 625 moved from x=560 to 556. Both trials shared the same mesh and six depth maps.

## Review and recovery

Blind batch `4059E2DFF1411B86` paired 01 Tern with 02 Rowan. Both reviewers saw native fronts, turns, poses, profiles and the original. One also inspected the rears. All ten anonymous render files matched their source pixels. The six-view inspection included the oblique. Use `df36ef8` for Rowan’s original groom.

- 213 portable and 20 fitted tests passed. Two historical clipping tests lacked the r4 image fixture and are excluded.
- Both mesh audits passed. Contact matched at 0.00309 mm. The pose outside x 360:770 and everything at y ≥ 620 matched Rowan exactly.
- Replayed the six stills and eight groom arrays. All 96,111 strand centerlines cleared the mesh. Independent checks agreed on 40 shafts. The minimum gap after subtracting radius was 0.302 mm across 1,160 samples. This checks static samples only. Motion and speech need separate validation.
- SHA-256 mesh: `33dc92c36c126aa30a0e3215d15ef21c30bb849e58a72eccf789620dc1501824`
- SHA-256 groom: `39ac945701c7c2155a916458be6cccecfee5e3c56abbb797ff2121f42847caa5`
- SHA-256 front PNG: `8e9365ac1a7042a4d51deef72eab26065dc8bd9f8b20ad51c0957a7f32a971a7`
