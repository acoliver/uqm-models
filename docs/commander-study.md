# Commander human study: transfer and motion experiments

## Current speaking-shot result

The latest reader-facing Commander result is Tern speaking in the station uniform with his arms folded. Start at the [results-first review](commander-review/README.md), see the [wide and close views plus full reel](commander-review/station.md), or read the [portable build and `--say` guide](commander-build.md). That fixed-camera 2.5D result retains Tern's face, uniform and folded pose; the face patch moves, and the physical reaction remains open for review.

This study covers separate earlier full-image transfer, Blender rig and motion experiments. Their limitations and failures below apply to those experiments. They do not describe the station pair.

## Earlier transfer and motion evidence

### Verdict

The historical cut-and-bridge assembly is rejected. Its seam audit passed the null boundary check, but the assembled neck and shoulder transition failed visual review. That method is not recommended. The evidence below concerns a continuous-surface transfer and a separate motion demonstration. Neither result establishes general human-modeling performance or production approval.

### Reproduce the recorded runs

Run from the model repository root, or set `UQM_MODELS_ROOT` to that directory. `UQM_LOCAL_TOOLS` optionally overrides the provisioned local tools directory; otherwise the examples use the sibling `3d` directory. The commands use existing local Blender, Python, models and resources. They do not download or install anything. The study scenes, renders and logs under `scratch/human-lab/` are local experimental media, outside version-controlled assets and outside the game transfer flow.

```sh
M="${UQM_MODELS_ROOT:-$PWD}"
T="${UQM_LOCAL_TOOLS:-$(dirname "$M")/3d}"
H="$M/scratch/human-lab"
export BLENDER_USER_RESOURCES="$T/blender_user"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
```

The full-image Commander run was built fresh from `characters/races/commander/hero.png` into `H/complete/`:

```sh
nice -n 10 "$T/venv/bin/python" "$M/tools/build_character.py" \
  --image "$M/characters/races/commander/hero.png" \
  --output-dir "$H/complete" --resources "$T"
```

It uses the complete source image for body pose detection and a configured face crop. It writes new body and face fits, then transfers the fitted face onto the body surface. The recorded `H/complete/build-evidence.json` reports the detected shoulders, elbows and wrists. Segment lengths remain calibration inferences: shoulder-to-elbow 0.31 m and elbow-to-wrist 0.255 m, because projected spans exceeded those bounds. Hip-to-knee and knee-to-ankle are also priors because the landmarks were occluded or below the confidence threshold. The body height assumption is 178 cm with 74% visible height.

The standalone motion run is a different experiment. It used the already-produced `H/transfer/commander/` scene, whose body and fitted face are equivalent to the calibrated Commander fit used for this motion trial. It did not rebuild the full image or consume `H/complete/` as its input. Its reproduction command is:

```sh
cd "$M"
PYTHONPATH="$M/tools" OMP_NUM_THREADS=2 nice -n 10 "$T/venv/bin/python" -m human_motion.cli \
  --transfer-dir "$H/transfer/commander" \
  --output-dir "$H/motion" --keep run.sh --keep run.log \
  --reference "$M/characters/races/commander/hero.png" \
  --evaluator "$H/fold-fit/evaluate.py" \
  --evidence "$H/from-image/commander/build-evidence.json" \
  --blender "$T/blender/blender" --blender-user-resources "$T/blender_user"
```

Use a fresh output directory, or the existing output marked as owned by the motion tool. Do not substitute `$H/complete/transfer` for the standalone input when reproducing the recorded metrics. For command options, output contracts and test commands, see [Human workflow](human-workflow.md) and [Human motion](human-motion.md).

## What the recorded evidence says

**Measured and audited:** the fresh full-image transfer at `H/complete/transfer/` passed all 17 reopen checks and retained 53 expression keys. Its audit reports a closed skin surface with 0 boundary and 0 nonmanifold edges, 0 flipped triangles in the fitted region, and 0 added head-region self-intersection pairs. The 381 aligned landmark pairs have a mean gap of 4.70 mm and a 95th-percentile gap of 9.88 mm before fitting; the final fit reports 2.94 mm mean and 7.44 mm p95. The audit also measures 27.15 mm lip-gap change for `jawOpen`, and 94.2% closure for the keyed blink while the other eye remains open. These checks cover mesh integrity and isolated expression motion. They do not approve visual likeness.

**Motion measurements:** `H/motion/metrics.json` records 168 measured frames, a successful fresh-process reopen with 0 m error at start, fold and loop end, and no new non-adjacent crossings beyond the fitted-fold baseline. That baseline already contains 21 `hand_r|lowerarm_l` polygon pairs. The neck check recorded 0 tears and 0 folded triangles; maximum edge stretch was 1.44 at frame 104, compared with 1.42 in the input fold. The selected `raise-fold` arc measured minimum sweep clearance of 109 mm left and 65 mm right. Path deviation peaked at 1.86 degrees; the largest per-frame rotation step was 5.3 degrees. The report and preview establish those checks for this scene and motion only.

**Observed in the saved renders:** the fold does not achieve hand contact. The left hand stops about 38 mm short of the right upper arm. The right hand overlaps the left forearm in 21 polygon pairs. The wrists do not travel, and the fingers stay open until halfway through the fold, making the approach look flat. The head yaw also shows lower-jaw lag, measured up to about 14 mm in the face region. Combined expression keys have hidden eye and mouth-part crossings. These defects remain open despite the passing motion audit.

## Review the historical scenes and keyframes

Open the saved scenes in Blender and inspect the actual renders at the paths below. The comparison sheets are indexes, not substitutes for examining individual views.

- Full-image build: `H/complete/transfer/Human.blend`; overview `H/complete/transfer/comparison.png`. Review `H/complete/body/front.png`, `quarter.png`, `neutral.png`, `reference-fit.png`, `H/complete/face/visual_sheet.png`, and transfer renders `upper_front.png`, `upper_quarter.png`, `fold_front.png`, `fold_quarter.png`, `head_side.png`, `head_yaw.png`, `blink_L.png`, `blink_R.png`, `jaw_open.png` and `fold_yaw_blink_jaw.png` under `H/complete/transfer/renders/`.
- Motion demonstration: `H/motion/Human.blend`, `H/motion/sheet.png` and `H/motion/preview.gif`. Inspect front and quarter renders under `H/motion/renders/`, especially `f0048.png` for the held fold and `f0104.png` for the largest neck stretch. Frame 168 closes the loop in the scene assessment; rendered frames end at 167. The `renders/heads/` sequence contains sampled face motion.
- Motion timing at 24 fps: frames 1-8 are neutral; arms fold during frames 8-44; frame 48 is the exact folded hold; head turns, blinks and speech keys run through frames 52-122; arms unfold during frames 124-158; frame 168 closes the loop. The original input fold is frame 2 in the transfer scene.
- Historical bridge assembly: the CLI instructions in [Human assembly](human-assembly.md) are retained for context. Do not treat a zero seam gap or null-boundary pass as a visual pass.

Keep two evidence categories separate during review. Detector coordinates and confidence are image observations. Hidden wrist depth, occluded limb geometry, weak-perspective scale and body segment lengths are inferred from priors. A single image does not determine those quantities.

## Limits of these historical experiments

The earlier `human_assembly` bridge result passed its null-boundary seam check but failed visually at the neck/shoulder join. It remains rejected. For the continuous transfer, `H/complete/transfer/audit.json` establishes topology and isolated-key behavior, while rendered likeness, extreme combined expressions and motion defects require visual review. The experiment's fold has a hand gap, overlap, flat finger approach and jaw lag.

The Syreen control did not build. `H/from-image/syreen-build.log` records `build_character: no body pose detected` for `characters/races/syreen/hero.png`. It is a failed control, not evidence of a successful second character or a transferable result. The full-image Commander case is one character and one source image. No general claim follows from these runs.

## Research context

The local [human system research note](human-system-research.md) briefly documents Lynn Cole's published Stick Man v0.3.0 geometry exports and the `scoundrill-geometry` routines for unskinning and verifying corrective morphs. Those routines require an existing rig, weights and posed mesh; the note does not support inferring a rig or pose from one photo. It also records the limits of the public Actamorph evidence. These citations provide technique context, not validation of the UQM Commander results.
