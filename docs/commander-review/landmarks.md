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
