# One-command human build from a complete reference image

`tools/build_character.py` takes the full `hero.png`. It runs local MediaPipe face and pose detection, makes a padded face crop, translates observed pose landmarks into calibrated weak-perspective proportion observations, builds the editable MPFB body, runs the bounded ICT face fitter and transfers the fitted face onto the continuous body surface with `human_transfer` unless `--parts-only` is set. Full builds have one assembly path: the continuous transfer. The build does not cut the body's head off, bridge a donor head onto the neck, or invoke `human_assembly`. It does not read old character builds or fit coefficients. Every external model, executable and calibration file comes from one absolute resources directory.

## Local resources

The default resource layout is:

```text
$T/
  blender/blender
  venv/bin/python
  blender_user/
  models/ICT-FaceKit/FaceXModel/
  models/mediapipe/face_landmarker.task
  models/mediapipe/pose_landmarker_heavy.task
```

The version-controlled `recipes/people/human-body-calibration.json` is used directly; no calibration copy is needed under `$T`. Set `BLENDER_USER_RESOURCES` to the provisioned MPFB Blender resource directory. No downloads or installs occur in this build command. The input-specific profile is automatically selected from `recipes/people/<race>.json`, with `--recipe` available for an explicit profile.

The local experiment outputs under `$M/scratch/human-lab/` are disposable study media, not repository assets or game inputs. Keep generated blends, renders, logs and comparison sheets local; the standard build and continuous face-transfer path do not consume this experimental media directory. The historical cut-and-bridge assembly failed visual review despite passing a seam-boundary check, so it is rejected and is not part of the transfer flow.

## Build Commander parts and retain fitting evidence

```sh
M="${UQM_MODELS_ROOT:-$PWD}"
T="${UQM_LOCAL_TOOLS:-$(dirname "$M")/3d}"
export BLENDER_USER_RESOURCES="$T/blender_user"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
nice -n 10 "$T/venv/bin/python" "$M/tools/build_character.py" \
  --image "$M/characters/races/commander/hero.png" \
  --output-dir "$M/scratch/human-lab/entry/commander" \
  --resources "$T" --parts-only
```

The directory must be absent or empty. Body and face outputs have stable paths `body/Body.blend` and `face/Face.blend`. `build-evidence.json` records the source, face crop bounds and method, detector landmarks, each body segment's image measurement or calibration inference, body scale assumptions and artifact paths. `body/fit.json` distinguishes image-plane lower bounds from calibrated template priors and held-out estimates. The face fitter's bounded identity coefficients, diagnostics and provenance remain under `face/`.

People profiles can carry authored body-pose inputs through the same CLI: `reference_arms` supplies side-specific body-local elbow/wrist observations, confidence and depth priors; `reference_controls` supplies named bone Euler controls; and `poses` supplies additional keyed pose frames. These values are copied into the body build configuration and retained in `build-evidence.json`. `render_views` selects the body pose study renders. Keep landmark hypotheses in the profile rather than character-specific logic in `tools/build_character.py`; the body solver and reopened blend report the evaluated rig result separately from its requested targets.

`--parts-only` intentionally stops before transfer while body/face work can proceed independently. The standard one-command form omits `--parts-only` and then runs `human_transfer.cli` on the just-built `body/Body.blend` and `face/Face.blend`, writing `transfer/Human.blend`, `transfer/audit.json`, `transfer/transfer-report.json` and `transfer/comparison.png`. The build fails if the reopened transfer audit does not pass all 17 checks with exactly 53 expression keys, or if any required transfer artifact is missing:

```sh
nice -n 10 "$T/venv/bin/python" "$M/tools/build_character.py" \
  --image "$M/characters/races/commander/hero.png" \
  --output-dir "$M/scratch/human-lab/complete" \
  --resources "$T"
```

For already-produced parts, the transfer invocation is:

```sh
PYTHONPATH="$M/tools" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
nice -n 10 "$T/venv/bin/python" -m human_transfer.cli \
  --body "$M/scratch/human-lab/entry/commander/body/Body.blend" \
  --face "$M/scratch/human-lab/entry/commander/face/Face.blend" \
  --output-dir "$M/scratch/human-lab/entry/commander/transfer" \
  --reference "$M/characters/races/commander/hero.png" \
  --detector "$T/models/mediapipe/face_landmarker.task" \
  --blender "$T/blender/blender" --blender-user-resources "$T/blender_user"
```

`build-evidence.json` records the transfer audit, report and comparison paths, its pass state, check count and key count, plus the input body, face and reference image. `transfer/transfer-report.json` records input SHA-256 values and the fit and key-transfer measurements. Profiles carry transfer options under `transfer`: `config` names a `human_transfer` config JSON relative to the model root, and `reference_crops` overrides the comparison-sheet crops. The default transfer uses the ICT FaceKit donor ranges and the `330,0,750,831;420,0,660,280` reference crops of the Commander image.

## Transfer test

The Syreen image is a different identity and a reclining pose. It is an independent transfer/control run, not held-out same-identity pose validation. It receives a race-specific neutral height profile, fresh face fit, and the same calibrated proportion priors. Its occluded body regions remain inferred and depth remains ambiguous.

```sh
nice -n 10 "$T/venv/bin/python" "$M/tools/build_character.py" \
  --image "$M/characters/races/syreen/hero.png" \
  --output-dir "$M/scratch/human-lab/entry/syreen" \
  --resources "$T" --parts-only
```

Use a `face.crop_fraction` array `[left, top, right, bottom]` in a race profile to bypass face detection when the full image has multiple faces or an ambiguous detector result. Fractions are normalized to the full source image; an optional `face.yaw_radians` sets the crop's camera yaw (Commander is a verified frontal crop at zero yaw). The Commander profile maps the actual 1891 x 831 input to the previously validated `[420, 0, 660, 280]` face crop. For general character profiles, preserve measured versus inferred geometry as separate evidence. A single image cannot determine depth, hidden anatomy or true foreshortened segment lengths. A projected span is a lower bound; weak-perspective scale uses calibrated stature and an explicit visible-height fraction. The body fitter applies bounded rest proportions and retains those uncertainties in its report. The bounded face fit and numerical audits do not certify visual likeness or anatomy. Inspect outputs before approval. The continuous transfer produces no neck seam, so there is no bridge or neck-seam check to run; the transfer audit checks surface topology, expression-key isolation, rig action preservation and pose preservation outside the face region instead.

## Focused test

```sh
cd "$M"
PYTHONPATH=tools python3 -m pytest -q tests/test_build_character.py
```
