
# Fitted, editable human body

## Body-local arm observations and forward-kinematic validation

`solve_arm_observations` solves a two-segment arm from a physical shoulder center, configured elbow/wrist landmarks, segment lengths and rest bend direction. Its coordinate contract is body-local metres, +Z up, and a declared front axis (normally -Y). Observation entries carry `point` and `confidence`; individual coordinates may be `null` when occluded. The solver uses the supplied near-camera depth prior for unknown/low-confidence depth, and per-arm depth offsets can separate otherwise overlapping limbs. It returns solved elbow/wrist positions, source-observation values, prior metadata and explicit/manual-observation flags. No character-specific landmark values are built into the API.

The Blender builder can consume `reference_arms` configuration. It aims the upper and lower rig bones at the IK solution, applies optional forearm roll around the forearm's local long axis, and applies configurable digit curls when those bones exist. `body.sex` and `body.macros` pass through the MPFB phenotype function before rest mesh creation; the build report records the resolved gender, muscle, weight, proportion and height macro values. When no image-view fit is supplied, configured template segment lengths still deform the rest skin and connected rig bones.

The build independently measures the posed shoulder, elbow and wrist from the evaluated rig after posing. These FK measurements and target errors are diagnostics only; they are not solver inputs. A successful FK check establishes chain position and segment length, not surface clearance or contact. Inspect neutral-clay front and quarter renders and run the reopened scene audit separately. `scratch/human-lab/armfix/README.md` gives a complete configuration and rerunnable Blender command.

## Image-plane arm fitting with rigid lengths

A `reference_arms` side may carry `image_landmarks` instead of body-local `observations`. Each `elbow`/`wrist` record holds `uv` and a `confidence` weight (`detector_confidence` keeps the detector value). `uv` is torso-normalised: `u = (x - shoulder_mid_x) / shoulder_width` toward +X and `v = (shoulder_mid_y - y) / (shoulder-to-hip height)` downward, computed from the detector's own shoulder and hip landmarks. `torso_plane_point` maps it onto the rig's shoulder and hip joints, so no metric camera is assumed.

`fit_arm_to_image_plane` then fits elbow and wrist in 3D with both segment lengths exact by construction. It minimises confidence-weighted front-view (x, z) error plus `depth_weight * (y - depth_m)^2` per joint. When the reference forearm is longer than the rig forearm, the error is shared by confidence: the elbow moves toward the wrist instead of clamping the wrist alone. Depth priors carry the layering that one front image cannot observe, such as which forearm is in front. The fitted joints pass through `solve_arm_observations`, so the existing two-bone aim and FK check still apply.

Optional hand-placement terms are available and are tested on analytic cases:

- `image_landmarks.contacts`: capsule rows that pull a point `extension_m` past the wrist to `standoff_m` from a posed target bone. `segment_range` restricts the bone and `offset_m` shifts the line, for example onto a limb's front surface. Arms are first solved without contacts, then re-solved `contact_passes` times against the posed opposite arm.
- `palm_contact`: a bounded forearm twist (`twist_swing_alignment`) followed by a bounded wrist swing (`swing_point_to_segment_surface`) that lands the palm centre on a target-bone line. The palm normal is `palm_normal_local` (+Z on the MPFB hand bone).

On the Commander fold these hand terms did not lower exact crossings. When the visible hand was pulled onto the opposite upper arm, its fingers went into the opposite forearm near the elbow (`scratch/human-lab/fold-fit/lab-s6`…`s11`). The retained configuration uses landmarks, depth priors, right forearm roll and digit curls only. `scratch/human-lab/fold-fit/README.md` records the measurements and the rebuild command.

The human-body tools create a fresh MPFB `game_engine` body, fit shared rest proportions, apply them to skin and skeleton, and save an editable Blender scene. Generated results stay in an isolated body-lab directory.

## Proportion fitting under weak perspective

`fit_projected_proportions` treats an image-plane span divided by its per-view camera scale as a lower bound on 3D segment length. It cannot shorten a rest segment from foreshortening. With no depth information, the fitted rest length stays at its reference/template prior, constrained by a bounded relative-anatomy interval. The per-view nuisance report records the camera scale, implied orientation, absolute depth magnitude and unresolved depth sign. Orientation and depth therefore explain a short projection without changing shared anatomy.

When a pose has known 3D geometry, its projected fraction can be supplied. Those estimates are pooled robustly across training poses inside the template-relative bounds. Occluded or detector-ambiguous landmarks retain explicit confidence and ambiguity metadata. Held-out poses are excluded from fitting and scored separately. Other identities are excluded from training and carry a distinct identity label in the score. A same-identity novel pose with known 3D, camera projection and occlusion is required for pose generalization; another person's measurement is only a separate identity control.

The existing `fit_shared_proportions` remains for callers whose input lengths are already calibrated 3D measurements. It must not be fed raw projected spans.

## Reproduce calibrated Commander study

Commands use the local Blender/Python environment and render only non-photoreal grey clay:

```sh
M="${UQM_MODELS_ROOT:-$PWD}"
T="${UQM_LOCAL_TOOLS:-$(dirname "$M")/3d}"
export BLENDER_USER_RESOURCES="$T/blender_user"
export OMP_NUM_THREADS=2
nice -n 10 "$T/blender/blender" -b --threads 2 --python-exit-code 1 \
  -P "$M/tools/human_body/build.py" -- \
  "$M/scratch/human-lab/body/calibrated/build-config.json" \
  "$M/scratch/human-lab/body/calibrated"
nice -n 10 "$T/blender/blender" -b --threads 2 --python-exit-code 1 \
  -P "$M/tools/human_body/audit.py" -- \
  "$M/scratch/human-lab/body/calibrated/Body.blend"
PYTHONPATH="$M" python3 -m pytest -q "$M/tests/test_human_body_system.py"
```

Outputs include `Body.blend`, `fit.json`, `Body.audit.json`, `neutral.png`, `reference-fit.png`, `fold.png`, `bend.png`, and `release.png`. Frame 1 is rest; frame 2 is the explicit crossed-arm reference; subsequent frames are the named authored controls. The face registration anchors remain `FaceAnchor.eye_l`, `FaceAnchor.eye_r`, `FaceAnchor.chin`, and `FaceAnchor.neck`.

The fit config records the crossed-arm 195 mm upper-arm span as an ambiguous projected lower bound. The same-identity held-out novel reach has known 3D segment vector, projected depth, occlusion fraction and sources. A second held-out record represents a different identity and cannot change Commander proportions. These are synthetic validation data and declared pose assumptions, not measurements from a second Commander photograph.

## Geometry, controls and audit

For each available segment, the builder applies a smooth vertex-group-weighted axial rest deformation, protects hand influence at the wrist, and updates connected rest bones. The JSON reports target and actual segment lengths, moved vertices, maximum displacement and the bounded fit. Pose controls are named XYZ local Euler radians. The builder rejects unknown bones, non-finite controls and wrong-sized control vectors before animating.

The reopened Blender audit checks the actual saved file: body and rig presence, neutral frame, reference motion, anchor contract, rest and posed joint continuity, skin movement for every control frame, and neutral surface reproducibility after the pose round trip. It emits a machine-readable audit JSON beside the blend. Analytic IK, detector ambiguity, robust held-out separation and high-folded projection have unit tests. Visual clay review is still required to judge silhouette and local skin deformation; numerical rig continuity cannot certify anatomical quality or contact realism.
