# Talana | native MHR LOD1 head

Open `bald-full.png` and `matte-full.png` for the complete head. The camera is translated down 125 pixels to include the crown. `bald.png` and `matte.png` use the exact 1306 × 1204 reference frame, which crops the crown. The matte uses smooth angle-weighted surface normals and depth-based occlusion without the portrait texture.

## Rebuild from reef

```sh
bash port/run fit.py
bash port/run render.py
bash port/run test_port.py -v
```

The launcher runs inside port using the reef-relative `../../../../3d/venv/bin/python`, CPU 0, nice +10 and local caches. `native.py` imports the MHR loader and assets from `body/build.py`, bypassing its pose builder. Rest has zero identity, expression, and all 204 parameters including root rotations, with correctives disabled. Positions are native axes in mm. The only image input is `../obsidian/ember/release/tide.png` relative to reef.

## Reuse

`talana.npz` contains `rest`, `fitted`, `faces` (indices local to this head), `ids` (original MHR indices), native skin indices and weights, `local_delta`, `head_state`, camera, source projections and fit anchors. To read just the geometry use `a = numpy.load('talana.npz'); v, f = a['fitted'], a['faces']`. Recompute normals after changing shape. The open neck attachment is trimmed for previews only.

Example with a new identity and head orientation, from reef:

```sh
bash port/run - <<'PY'
import fit, native, numpy as np
v, faces, state, names = native.evaluate(changes={'head_lean': .15}, identity0=.8)
updated = fit.apply(v, state, names)
a = np.load('talana.npz')
head, triangles = updated[a['ids']], a['faces']
print(head.shape, triangles.shape)
PY
```

For external MHR output, pass the unbatched vertices multiplied by 10 (cm to mm), unbatched global skeleton state with xyzw quaternion in columns 3:7, and matching skeleton joint names. Apply once, before any scene transform, on the same native LOD1 vertex ordering. The function rotates the stored millimetre offsets by the current `c_head` orientation and adds them to the indexed vertices. It returns a copy. Scale changes, large identity changes and articulated jaws may need refitting. This is a post-skin corrective, with no change to the rig parameters.

## Fit and limits

`landmarks.csv` records the 57 manually selected correspondences. L/R are image sides. Eye centres use barycentric samples on the native ocular triangles. The orthographic camera uses 4.39 px/mm; its row-vector formula is `v @ camera[:3] + camera[3]` with positive depth toward the viewer. A regularized multiscale 3D Gaussian field solves image-plane residuals. Broad depth adjustments preserve native detail; a smooth neck gate and 23 mm soft bound constrain displacement. The rebuilt 5,482 vertices and 10,914 triangles measured 20.37 → 1.66 px RMS on fit anchors, under 0.02 px at each iris, 11.45 mm maximum movement, and zero reversed triangle normals versus rest. These measure fit to the chosen anchors only.

The static renderer z-tests triangles, interpolates projected coordinates per pixel, masks hair and metal and synthesizes scalp shading and grain from clear forehead skin. The reference already contains lighting. The fitted lids and lip contour are geometry, while irises, lashes, visible teeth and the parted smile rely on frontal texture. The native mouth remains closed in matte. Hidden depth, scalp, ears and profile are estimates. There is no back-view texture, independent gaze or speech validation.
