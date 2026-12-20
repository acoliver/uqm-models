# Bone-angle-driven elbow corrective on Commander

This experiment uses the render-visible `Commander.NeckV3.Body.NOT_DELIVERABLE` from `characters/commander/source/Commander_Speaking.blend`. It duplicates the skin and preserves the enabled production modifier stack, including final subdivision and the centre-line Geometry Nodes modifier. The similarly named `Commander.NativeBody.NOT_DELIVERABLE` is a different body and is not the rendered skin in this comparison. The source blend remains unchanged.

## Native bone-angle activation

The LIVE duplicate adds a shape key that supplies up to 6 mm radial elbow volume in a rest-space region selected by right upper-arm and forearm deform weights. Its scripted shape-key driver reads Blender `TRANSFORMS` variables in `LOCAL_SPACE` directly from `upper_arm_fk.R` local X and `forearm_fk.R` local X/Y rotation channels. Each channel uses a symmetric compact quartic bump, full at peak angles `(75, 125, 20)` and zero at support boundaries `(0, 150)`, `(0, 250)`, and `(0, 40)` degrees for shoulder X, forearm X, and forearm Y respectively. Those boundaries keep the zero pose and sampled release outside activation. There are no custom rig properties, frame values, or synchronized helper props in the activation path. The experiment sets only pose-bone rotations.

The required fresh-process verification opens `live_elbow_ab.blend`, checks all three driver variables are `TRANSFORMS`, then changes only bone rotations for held `(0,0,0)`, target `(75,125,20)`, an independent perturbed intermediate `(42,93,13)`, and release `(10,20,0)`. It records the corrective value and the evaluated skin differences against `t06 existing`. This proves the reopened driver responds to native bone rotation for these sampled values; it does not establish response over the full joint domain.

## Fresh measured result

The reopened driver remained valid with three `TRANSFORMS` variables. Bone-only writes produced key values `0.0` at held, `1.0` at target, `0.43724063` at the perturbed intermediate, and `1.5654e-16` at release. Evaluated LIVE-versus-t06 max/RMS vertex displacement was 0/0 mm at held, 2.772/0.161 mm at target, 0.977/0.067 mm at the perturbed intermediate, and 0/0 mm at release. The centre-line OFF versus t06 maximum difference was 42.099 mm across these same poses. The fold elbow section used only six evaluated vertices, so its reported width/depth are sparse diagnostics and do not establish volume restoration. The matched PNG/GIF show the real rendered skin and a modest local target change. This prototype has not been shown to improve anatomy or intersections.

## Artifacts and reproduction

Fresh render, measurement, and reopen evidence are written to `scratch/human-lab/joints/driven/`:

- `live_elbow_ab.blend`: saved comparison scene.
- `fold_target_side_by_side.png`: matched render-visible fold target comparison.
- `bone_driven_motion.gif`: matched held, fold target, perturbed intermediate, and release sequence.
- `evidence.json`: source fingerprint, modifier stack, direct transform-driver inputs, rendered paths and measurements.
- `reopen_verification.json`: fresh-process driver validity, variable types and evaluated coordinates after bone-only changes.
- `*_*.png`: individual 960x720 renders for each variant and pose.

Run from the model workspace, with the configured Blender resources and two-thread cap:

```sh
M="${UQM_MODELS_ROOT:-$PWD}"
T="${UQM_LOCAL_TOOLS:-$(dirname "$M")/3d}"
cd "$M"
export BLENDER_USER_RESOURCES="$T/blender_user"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 10 "$T/blender/blender" --background \
  characters/commander/source/Commander_Speaking.blend \
  --python tools/joint_lab/live_elbow.py -- \
  "$PWD/characters/commander/source/Commander_Speaking.blend" "$PWD/scratch/human-lab/joints/driven"

nice -n 10 "$T/blender/blender" --background \
  scratch/human-lab/joints/driven/live_elbow_ab.blend --python tools/joint_lab/live_verify.py

"$T/venv/bin/python" tools/joint_lab/live_review.py scratch/human-lab/joints/driven
python3 -m pytest -q tests/test_live_elbow.py
```

## Interpretation limits

Compare `disabled` (centre-line ablation), `t06_existing` (source stack), and `live` in matched renders. These are separate comparisons: disabling the rendered skin's Geometry Nodes modifier measures its active effect; comparing LIVE to t06 measures the shape-key prototype. The legacy `joint-lab.md` t06 comparison concerns the archived primary `Commander.NativeBody.NOT_DELIVERABLE` object, which has no active Geometry Nodes center-line modifier. It is not evidence about this render-visible skin.

The local section and edge metrics describe evaluated mesh changes only. This experiment does not calculate triangle self-intersections, signed penetration depth, or hand-to-torso clearance. A changed section or pixel appearance is not proof of a useful volume correction or anatomical fidelity. Report held, target, intermediate, and release driver values and measured effects separately from the rendered visual comparison. Make no claims beyond the fresh evidence.
