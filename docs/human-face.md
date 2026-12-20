The bounded Commander result is recorded at `scratch/human-lab/face/bounded/`. Against the prior build, the recorded same 80-point front holdout decreased from 3.303 px to 1.583 px; identity L2 decreased from 35.355 to 12.344 and peak coefficient magnitude from 18.764 to 3.0. The baseline profile RMSE is invalid because it reused frontal correspondences. The selected fit has one coefficient at its ±3 bound, so the bound-hit remains a limitation for further review.

## Bounded fit calibration

The bounded fitter uses ICT's standard-normal identity coefficient convention. Each identity coefficient is solved within [-3, 3] using bounded robust least squares; the default identity prior is 1.0. Inferred views carry an explicit `view_weight` in the generic observation JSON API. Mouth landmarks stay out of identity fitting, and expression channels are fitted as separate nuisance terms. The build holds out every fifth mapped front landmark for a score without using it to estimate identity.

For the Commander run, only the real front portrait supplies identity correspondences. The external side image is labeled inferred and retained as a contour-only input record. Its frontal 468-point surface correspondence is deliberately not reused: its profile contour count and provenance are reported, and it is excluded from fit and numeric profile scoring until a view-specific visible-surface correspondence is validated. This is safer than interpreting two sides of a frontal landmark layout as profile observations.

The output `visual_sheet.png` combines neutral clay, textured neutral, blink, open jaw, and clay/textured profile renders. The Blender asset continues to be prepared and reopened through the existing scene pipeline, preserving the separate eye, mouth, gums, and teeth geometry and established shape-key controls. Reopen validity and landmark metrics do not constitute likeness approval.

# Human face fitting and build

The `human_face` package fits an ICT FaceXModel neutral identity to pixel landmarks and creates an appendable Blender face. Model coordinates entering `fit.py` use metres, +Z up, +Y rearward and forward -Y. ICT assets are stored in centimetres with Y up and Z toward the viewer. `fit_commander.ict_to_blender_space()` applies the coordinate conversion to neutral vertices, identity deltas and expression deltas before projection or fitting.

The morphable model has 100 identity components and 53 ARKit expression channels. Landmark observations can specify yaw, camera scale/translation, confidence and visibility. The fitter excludes unobserved points and estimates per-view expression coefficients separately from the shared neutral identity. Held-out expression scoring solves absolute coefficients against the neutral surface, rather than treating each iterate's residual as a new absolute coefficient.

## Reproducible build CLI

Use a JSON manifest with a real front view and an optional profile. Paths for images are relative to the manifest:

```json
{
  "front": {"name": "front", "image": "portrait.png", "yaw": 0.0},
  "side": {"name": "inferred_profile", "image": "side.png", "yaw": 1.5707963267948966, "inferred": true}
}
```

The front image is required. The profile is optional. Declare the ICT asset directory, MediaPipe detector task, Blender executable and a new/empty output directory explicitly. Run with the project virtual environment and bundled Blender:

```sh
M="${UQM_MODELS_ROOT:-$PWD}"
T="${UQM_LOCAL_TOOLS:-$(dirname "$M")/3d}"
H="${UQM_HUMAN_LAB_ROOT:-${TMPDIR:-/tmp}/uqm-human-lab}"
cd "$M"
mkdir -p "$H"
PYTHONPATH="$M/tools" nice -n 10 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  BLENDER_USER_RESOURCES="$T/blender_user" \
  "$T/venv/bin/python" -m human_face.build \
  --manifest "$H/references.json" \
  --model-dir "$T/models/ICT-FaceKit/FaceXModel" \
  --detector "$T/models/mediapipe/face_landmarker.task" \
  --output-dir "$H/face-build" \
  --blender "$T/blender/blender" \
  --python "$T/venv/bin/python"
```

The command renders an unfit template, detects the manifest images, fits a fresh identity, projects the front reference texture, builds `Face.blend`, renders inspection poses, reopens and validates the saved file, and writes `build_record.json`. Existing non-empty output directories are rejected. `fit.json` records identity and expression coefficients, camera calibration and per-view residuals. The build record stores input image, detector and model-asset SHA-256 values, calibration assumptions, validation results and limitations. It never reads old Commander identity coefficients.

For manual landmark fitting, `python -m human_face fit --model model.npz --observations views.json --output fit.json` supports the lower-level API. A JSON observation contains `name`, `yaw`, `vertex_ids`, `pixels`, and optional `confidence`, `visible`, `scale`, `translation` and `expression_basis`. `Observation`, `fit_identity`, `project_points` and `FitResult.score_view()` are the Python API.

## Asset interface and validation

Append collection `HUMAN_FACE` from `Face.blend`. Its head-space root is `HumanFaceRoot`, in metres, +Z up and forward -Y. `EyeAnchor_L`, `EyeAnchor_R` and the estimated `NeckAttach` anchor are provided for body-rig alignment. `prepare_scene.py` packs the projected image, keeps the eyes, mouth socket, gums and teeth, creates head-space anchors, renders front/quarter/profile and motion samples, and saves the appendable asset. The reopened asset is checked by `validate_blend.py`.

The mesh retains 53 expression keys with a zero-valued Basis, including independent eye blinks, jaw opening, lip closure, smiles and visemes. Fitting excludes mouth landmarks from identity so the observed slight smile does not enter the neutral geometry coefficients. The front texture still depicts the portrait's smile. The mouth texture is therefore expression-bearing even though the geometry channels are separate; a neutral-mouth texture reference or reviewed mouth-region replacement is needed for a fully neutral textured asset.

## Earlier unconstrained Commander baseline

The earlier CLI-built asset is `scratch/human-lab/face/rebuilt/final-deliverable/Face.blend`; its complete record and views are alongside it. The primary reference is a 240 x 280 crop from `characters/races/commander/hero.png`, crop bounds [420, 0, 660, 280] px. The optional side image is an inferred fitting reference, not established as the same identity, pose or camera capture. This run reports 3.43 px front RMSE over 398 mapped points and 18.14 px inferred-profile RMSE over 398 points. The fit identity L2 norm is 35.35 and its largest coefficient magnitude is 18.76. Profile correspondence currently reuses the front surface vertex map, and profile occlusion is not estimated. These profile residuals cannot validate profile accuracy; a view-specific visible-surface map is required before using a side view as a fit gate. `build_record.json` records input SHA-256 values, hashes for all 160 ICT model files, detector and tool versions, camera calibration, identity and expression coefficients, per-view errors, visibility limitations and inferences.

The fitted model was reopened successfully with 53 keys, zero-valued neutral Basis, packed portrait texture, eyes and teeth, `HUMAN_FACE` and `HumanFaceRoot`. Independent blink renders show the intended eyes closing. Jaw opening reveals a mouth cavity. The lip-close pose shows an obvious texture/geometry seam and is not visually acceptable. The textured neutral still carries the portrait's smile, and the neck/head donor geometry has a broad lower cut. These are observed defects; no final visual-quality or identity approval is claimed. Inspect the saved/reopened outputs, especially `motion_blink_L.png`, `motion_blink_R.png`, `motion_lip_seal.png`, `motion_jaw_open.png`, and the clay/quarter/profile renders before integration.

`tests/test_human_face*.py` cover coordinate conversion, front/profile camera projection, visibility filtering, shared identity and expression recovery, a second synthetic identity with an untrained held-out pose, manual observation loading, and manifest validation. Their results establish software behavior, not anatomical likeness or quality of the fitted Commander face.
