## Source audit for the archived t06 trial

The run requested for this historical comparison loads the immutable archived file at `$T/scratch/commander_wrap/under_biceps_contract/work/commander_human_rebuild_20261111/arm_rest_sculpt_01/trials/t06.blend` (SHA-256 `9effd3faabaf28acc9d9b948ce76002aed91717a4f97a392cef09a1a58f4506e`). The source builder is `.../arm_rest_sculpt_01/scripts/build3.py`. That builder describes and installs a Geometry Nodes center-line modifier on `Commander.NativeBody.NOT_DELIVERABLE` and separately installs nodes for sleeve refit. Inspection of archived t06 shows the primary `Commander.NativeBody.NOT_DELIVERABLE` has Armature, Armature PV, two Mask modifiers, and Final skin subdivision, with no Geometry Nodes modifier. It contains the orphaned `Arm centre-line path (replaces posed arm field shape)` mesh object, which is not a deformation effect. The render-visible `Commander.NeckV3.Body.NOT_DELIVERABLE` is a separate object and does carry the center-line nodes modifier. The archived comparison below measures only the primary body's saved modifier stack and shape-key effects; it makes no claim about that render-visible body's active stack.

## Fresh validated t06 run

Artifacts are in `scratch/human-lab/joints/validated/`: `comparison.png` is the five-sample, three-column visual matrix; `motion_comparison.gif` is the live sequence; `metrics.csv` and `comparison_summary.csv` hold per-sample values; `experiment.json` records the motion/channel mapping; `t06_reopen_baseline.blend` is a byte-for-byte copy; and `reopen_check.json` records an independent Blender-process reopen and evaluated surface hash. `probe_t06.py` and `verify_reopen.py` are owned reproducibility helpers. The recorded measured elbow bends are about 45.69° at nominal open/zero, 110.69° at the nominal 65° open sample, 170.69° at fold, 123.69° at the held-out 78° intermediate release, and 65.69° at release. These are evaluated segment angles, not the control values.

The fresh primary-body comparison shows that saved V7/V8 has no section-area, depth, crease or wrist effect at the sampled fold: fold stretch p95 changes from 2.17498 to 2.17631 and candidate pairs from 762 to 763. Saved V18 changes fold candidate pairs from 762 to 775; at held-out release those pairs are 539 versus 556, and on release 429 versus 442. The V18 section-area values are 0.00611947 m² at fold versus 0.00611947 m² baseline, 0.02159808 versus 0.02160929 m² at held-out release, and 0.03168184 versus 0.03252360 m² at release. Thus V18 has measurable effects, including a release-area reduction and more candidate intersections; it does not pass as a useful corrective. This is a subdivision-disabled, arm-weight BVH candidate diagnostic, not a penetration certification. The visual sheet shows the same global poses in each column, and the legacy differences are visually negligible at this framing.

The pure-Python `AngleDrivenCorrective` primitive added with this run supplies a compact-support smoothstep field and is covered by boundary and invalid-input tests. It is not yet installed as a native corrective shape key on t06. No new t06 corrective has been authored or validated. Consequently, this run corrects the source/modifier comparison and provides reopened, matched evidence, but it does not complete the requested applied pose-responsive corrective or its open/fold/release A/B validation. The existing source contains no supported evidence for a center-line geometry effect on the primary body, and V18 is demonstrably not a safe substitute.

# Controlled joint lab

This package provides a repeatable Blender motion comparison and a generic pose-space RBF displacement primitive. Character-specific bone names, controls and field names live separately in `tools/joint_lab/commander_config.json`. The test runner reads the existing Commander speaking blend and writes only beneath the ignored `scratch/human-lab/joints/` directory.

## Run

From the `tmp/uqm-models` directory:

```sh
M="${UQM_MODELS_ROOT:-$PWD}"
T="${UQM_LOCAL_TOOLS:-$(dirname "$M")/3d}"
cd "$M"
export BLENDER_USER_RESOURCES="$T/blender_user"
nice -n 10 "$T/blender/blender" \
  -b characters/commander/source/Commander_Speaking.blend \
  --python tools/joint_lab/experiment.py -- \
  "$PWD/characters/commander/source/Commander_Speaking.blend" \
  "$PWD/scratch/human-lab/joints/commander"
```

The loader fingerprints the requested blend and copies its exact bytes to `t06_reopen_baseline.blend` before any variant edits. The runner captures the loaded baseline's evaluated surface hash before changing corrective values. To verify the saved/reopened baseline independently, load the copied blend in a fresh Blender process, disable both body mask modifiers and `Final skin subdivision` (the experiment's common topology domain), evaluate the body, and compare the vertex-array hash against `baseline.json`. The original source is never saved by this runner.

## Comparison setup

All variants use the same `Commander.NativeRig`, right arm, nine identical sampled motions, and matching evaluated mesh/topology. A mutes the four saved V7/V8 pose drivers and zeroes `V18_FIELD_TRIAL`. B unmutes the V7/V8 drivers and keeps V18 at zero. C uses the same V7/V8 drivers and the source's saved V18 value. The V7/V8 key values are driver-controlled and must be allowed to evaluate from `shoulder.R`; writing the key values directly does not create the experiment. Inspection of both the requested source and archived `trials/t06.blend` shows that neither body has a Geometry Nodes modifier, even though each contains an orphaned “Arm centre-line path” mesh object. The `build3.py` procedure requires that final modifier. Therefore C is explicitly recorded as `C_saved_V18_only_incomplete_t06`; it is not a complete t06 result. No centerline-field comparison can honestly be inferred from these files. The runner retains the source unchanged and records this missing-field limitation rather than relabeling the V18 shape key as the fixed centreline field.

The sampled sequence covers neutral, 30/65/95-degree elbow bends, isolated plus/minus forearm rotation at a 25-degree elbow bend, a 75/125-degree shoulder/elbow fold, an intermediate 38/78-degree release, and a 10/20-degree released pose. Angles are commanded local control-channel values. The fold target additionally supplies `shoulder.R` Euler driver inputs ROT_X=15° and ROT_Y=8°; the intermediate uses 12°/8°, and neutral/open/release return them to zero. These two driver-gate inputs are explicitly separate from upper-arm FK swing and forearm axial rotation. Before the sweep, the runner perturbs both FK controls along local X/Y/Z by ±5 degrees and records evaluated segment direction changes plus wrist trajectory. It selects shoulder/elbow swing axes from X/Z by segment-direction response, and forearm axial rotation by hand-direction change relative to forearm-direction change. Calibration is stored in `experiment.json`; these are control-channel calibrations, not universal anatomical labels. CSV rows also record the saved V7/V8 driver outputs so failed activation is visible. Evaluated bone bend is reported separately from commanded flexion.

The terminal measurements are defined in `experiment.json`:

- Wrist drift: Euclidean world-space `hand_fk.R` head displacement from neutral, in metres.
- Section: convex-hull area and projected extents of right-arm deform-weight vertices within 8 mm of the elbow plane; projected into an orthogonal frame normal to the evaluated forearm segment.
- Edge stretch: posed/rest edge length ratio on edges whose endpoints have a right upper-arm/forearm deform weight above 0.02; report 95th percentile and maximum.
- Elbow crease proxy: dihedral angle between the Newell normals of exactly two incident, nondegenerate right-arm deform-weight polygons, for manifold edges whose midpoint lies within 35 mm of the evaluated elbow center; report mean, p95 and maximum. This measures local normal discontinuity, not curvature or skin-fold depth.
- BVH candidate crossings: pairs returned by self-overlap of the arm-weight polygon BVH, excluding pairs sharing any vertex. This is a candidate-pair diagnostic on the subdivision-disabled mesh, not a signed penetration depth or a complete anatomical-part crossing proof.

The runner writes matched clay arm-crop PNGs at neutral, open bend, fold, intermediate release and release, plus a CSV and JSON record. Run `"$T/venv/bin/python" tools/joint_lab/make_review.py scratch/human-lab/joints/commander` to produce a labeled `comparison.png`, side-by-side `motion_comparison.gif`, and compact `comparison_summary.csv` without altering the render pixels.

## Experiment outcome

At the 75° shoulder/125° elbow fold, the measured elbow flexion was 170.7° and the wrist-center drift from the matched neutral pose was 0.5718 m in all three conditions. With V7/V8 enabled, the driver values were 0.3788 each at the target and 0.8380 each at intermediate release; both returned to zero at release. The legacy corrections left wrist drift, section area/depth and elbow-crease p95 unchanged at reported precision. Their local BVH candidate-pair count rose from 762 to 763 at the target and from 539 to 541 at intermediate release. Edge-stretch p95 moved from 2.17498 to 2.17631 at the target. These results do not support an improvement.

The source V18 key changed evaluated geometry, but its candidate-pair count rose from 762 to 775 at the fold, 539 to 556 at intermediate release, and 429 to 442 on release. The required t06 centerline modifier is absent. This incomplete C result fails the controlled-field acceptance criteria. No Commander-specific RBF field was wired or promoted from this evidence.

## Reusable corrective primitive

`PoseCorrective` accepts a target pose feature vector (degrees), a per-vertex XYZ displacement, and per-feature radii. Its Gaussian RBF weight is exactly 1 at the target and decays smoothly with normalized pose distance. Applying the field at the target preserves the supplied corrective displacement exactly; moving away releases the field. This is generic math and has no implicit rig-specific angles or mesh access. `tests/test_joint_lab.py` checks target fidelity, release, argument validation, local-frame section area, wrist drift and edge stretch.

Commander currently has not been assigned a newly derived RBF displacement field by the experiment. The package therefore does not claim that this prototype improves the Commander asset. Only promote a Commander corrective after deriving its target displacement from same-rig A/B/C results, checking that neutral and release remain within baseline tolerances, and independently verifying rendered and geometric improvement. Store a future character-specific RBF target/radii/field configuration next to this Commander adapter, never in the generic primitive.

## Limitations

The runner disables both mask modifiers and final subdivision to keep vertex groups and edge identities aligned with the source mesh. Numerical comparisons cover that common lower-resolution deformation domain. They do not establish production-resolution deformation, full-surface signed intersections, left-side symmetry, or physical acceptance. The rendered clay crops are visual comparisons, not proof of contact safety. The repeated controls are evaluated in Blender; no original asset or non-owned work directory is changed.

## Native bone-angle corrective on the render-visible skin

`tools/joint_lab/live_elbow.py` builds an isolated comparison on the render-visible `Commander.NeckV3.Body.NOT_DELIVERABLE`. Its copied corrective shape key is driven by Blender `TRANSFORMS` variables for local-space rotations of `upper_arm_fk.R` and `forearm_fk.R`; the driver has no normalized rig properties or frame-based inputs. After saving, `live_verify.py` reopens the file in a separate Blender process, changes only pose-bone rotations, and records held, target, perturbed intermediate, and release evaluations. The intermediate pose is intentionally distinct from the sculpt/capture target. Comparison and metrics live under `scratch/human-lab/joints/driven/`.

The shape key is a small radial elbow-volume prototype. Its existence and bone-driven activation do not establish a useful anatomy correction. Read the fresh-process measurements and matched PNG/GIF before making claims about visible or geometric benefit. The held pose and release are expected to return to the baseline; the target and intermediate show measured effects only. This test uses Blender's native transform channels and therefore reads the rotation components provided by the active Blender build. It is not a dual-quaternion inverse.

`tools/joint_lab/correctives.py::capture_inverse_corrective` additionally implements a generic per-vertex affine/LBS inverse primitive. It returns rest-space deltas only when every blended linear transform is finite and conditioned and reconstruction meets tolerance. It is tested on synthetic affine matrices; it is not wired to Commander, does not invert Blender dual-quaternion skinning, and does not validate a real captured sculpt.
