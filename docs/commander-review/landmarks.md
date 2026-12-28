# Map a frontal portrait against the drawing

The local [Cypress comparison](http://127.0.0.1:18742/commander-landmarks/index.html) uses the original 263 × 305 crop and the 800 × 960 Cypress front. It needs the review server. The generator also works offline. Run from the models checkout with the same MediaPipe task and Python environment as [the face workflow](../human-face.md):

```sh
export PYTHONPATH=tools
../3d/venv/bin/python -B -m human_face.landmark_report \
  drawing.png cypress-front.png ../3d/models/mediapipe/face_landmarker.task \
  map.html --name Cypress --annotations docs/commander-review/cypress-anchors.json
```

Use one frontal face per image. For Cypress, crop `characters/races/commander/hero_shirtless.png` at Pillow box `(423, 0, 686, 305)` and use the original front render. The optional annotations are hand estimates in native pixels `[drawing xy, render xy]` for these specific images. Omit or remeasure for any other pair. Left and right refer to the viewer. The lower lobe points mark visible tips. The frontal painting does not establish the depth or location of the attachment behind them.

MediaPipe supplies 478 landmarks per face. A single translation, rotation and uniform scale register the render to iris centers 468 and 473. Both centers agree by construction. The top of the detected face oval is a forehead estimate; use the hand-marked diamonds for the hairline. The page embeds both images. Select **Overlay**, turn on **Displacements** and hide **Mesh** to see the direction from drawing to model. Tap a point to read the signed difference in drawing pixels. Positive x is right and positive y is down. The measurement table uses the eye axis; corner lift is positive upward from the central lip seam.

## Cypress sensitivity check

I repeated detection with scale and edge padding `(1,0), (.85,0), (1.3,0), (1,.03), (1,.06), (.85,.03), (1.3,.03)` on each image. I resized with Lanczos, replicated edges on each side by the indicated fraction of the resized dimension, mapped coordinates back to the input and registered all detections to the original drawing's iris centers. The ranges below cover the 49 pairings. They measure sensitivity to framing only. They are not statistical confidence intervals or a test for systematic detector bias on painted faces.

| Cypress minus drawing | Original pair (px) | Range (px) |
|---|---:|---:|
| Mean lid opening | −0.96 | −1.14 to −0.49 |
| Inner brow above eyes | +1.77 | +1.42 to +2.23 |
| Mouth corner lift | −1.17 | −1.26 to −0.44 |
| Eye line to chin | +0.78 | −1.41 to +3.35 |

The small eye and mouth changes warrant separate expression studies. Chin height alone is inconclusive. Inspect lighting, curvature and profile before changing depth. A front landmark match cannot establish character, hairstyle, ear anatomy or expression quality.

## Map the whole profile

[Full head](http://127.0.0.1:18742/commander-profile-map/index.html) · [Ear](http://127.0.0.1:18742/commander-profile-map/index.html#ear) · [Hair](http://127.0.0.1:18742/commander-profile-map/index.html#hair) · [Face](http://127.0.0.1:18742/commander-profile-map/index.html#face) · [Jaw and neck](http://127.0.0.1:18742/commander-profile-map/index.html#neck)

The only original portrait is frontal. The profile guide is an AI interpretation. All 80 pairs were marked by hand, including 21 around the ear. Hollow points indicate especially uncertain correspondences. The rear contour follows the hair; it cannot establish the shape of the skull underneath. The two insertion marks estimate where the visible ear joins the head. The upper rim and free tip have separate marks. Shading can obscure all four.

```sh
PYTHONPATH=tools ../3d/venv/bin/python -B -m human_face.profile_map \
  profile-guide.png cypress-profile.png docs/commander-review/cypress-profile.json \
  profile-map.html --name Cypress
```

Use right-facing inputs. [The annotation file](cypress-profile.json) records `[guide x, guide y, model x, model y]` at native size. Remeasure each changed input. `outline` and `structure` connect landmarks in sequence. `measures` gives a label, start, end and either a signed component (`x`, `y`) or straight-line length (`span`). Each detail view uses `[left, top, width, height]` in the guide frame. Select **Overlay** and **Displacements** for arrows from guide to model. Hover or tap either endpoint for the difference. Positive x goes forward and positive y goes down.

For Cypress the visible iris and mouth corner fix scale (1.3054), rotation (2.50° clockwise) and translation. Both anchors match by construction. No local adjustment occurs when zooming. Relative to the line from iris to mouth corner, the upper rim to lobe axis tilts forward by 12.2° in the guide and 4.5° in Cypress. The straight-line ear spans are close: 91.5% and 91.0% of the anchor distance. The upper rim projects about 37 guide pixels farther forward and the lobe about 7. Check the tilt, folds and attachment before resizing the ear.

To check sensitivity, I added independent uniform offsets between −2 and +2 native pixels to each coordinate of both anchors in both images, then repeated the alignment 10,000 times (NumPy `default_rng(37)`, shape `(10000, 2, 4)`). The middle 90% of upper rim horizontal offsets ran from +29 to +44 guide pixels. This tests registration sensitivity only. The inferred anatomy, projection and hand estimates carry additional uncertainty. Preserve frontal identity when testing changes in 3D.

### Testing ear placement in 3D

Treat the projected offset as a direction to test. `EarLandmarks.superior_helix_recline` is a posterior displacement in millimetres. Measure across the actual upper rim on both sides, including the apex beyond the inner fold chart. Checking only vertices inside the fold chart missed a failed fit where the top stayed in place. Compare the same points on neutral and held geometry. Keep the upper insertion and the free edge separate.

A second failure came from splitting the lower attachment and lobe by height. In the source mesh their heights differ by less than 0.1 mm. Pulling both down reduced their separation and turned triangles over. Use lateral position to blend `lobe_attachment_rise` and `lobe_tip_drop`, then inspect the space under the tip in front and three-quarter views. The displacement alone cannot establish a visibly free lobe.

To isolate lighting, render the same mesh without hair and compare depth, then switch off only the grazing term locally. This removed the thin orange edge but left the broad loop. Ending the cartilage above the lobule and using that open contour for both geometry and fold shading addressed the loop. Recheck the hair against the displaced mesh separately.
