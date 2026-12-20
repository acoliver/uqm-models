# Motion demonstration and validation on a transferred human

`tools/human_motion` takes the output directory of `tools/human_transfer` (a rigged MPFB body with the donor face fitted onto its continuous head and 53 expression keys) and writes a copy of the scene with an editable looping motion: the arms fold from neutral into the input's fitted fold, the head turns, the eyes blink one at a time, the mouth speaks with mild keys and smiles, and the arms unfold back to neutral. It then reopens the saved file in a fresh Blender process and measures every frame of the loop.

## Run

```sh
M="${UQM_MODELS_ROOT:-$PWD}"
T="${UQM_LOCAL_TOOLS:-$(dirname "$M")/3d}"
H=$M/scratch/human-lab
cd "$M"
PYTHONPATH="$M/tools" OMP_NUM_THREADS=2 nice -n 10 "$T/venv/bin/python" -m human_motion.cli \
  --transfer-dir "$H/transfer/commander" \
  --output-dir "$H/motion" --keep run.sh --keep run.log \
  --reference "$M/characters/races/commander/hero.png" \
  --evaluator "$H/fold-fit/evaluate.py" --evidence "$H/from-image/commander/build-evidence.json" \
  --blender "$T/blender/blender" --blender-user-resources "$T/blender_user"
```

`scratch/human-lab/motion/run.sh` holds the same command. The transfer directory must contain `Human.blend`, `work/transfer.npz`, `work/body.npz` and `work/config.json`; it is only read, and its files are hashed before and after the run. The output directory must be new, empty, or a previous `human_motion` output (marked by `.human-motion-output`), in which case the tool replaces only its own outputs. `--keep NAME` leaves a named file (for example a launcher and its log) untouched. Any other file makes the run stop. Each Blender stage runs in background mode with `--threads 2`. `--config FILE.json` overrides any field of `human_motion.config.MotionConfig`; unknown keys and invalid values are rejected. `--evaluator` and `--evidence` are optional and go together. The exit code is 0 when every check passes and 3 when the run finished with a failing check.

Outputs:

| Path | Content |
| --- | --- |
| `Human.blend` | Copy of the transfer scene with the motion actions assigned and the original rig action kept |
| `preview.gif` | Looping grey-clay preview, front and three-quarter views side by side, waist up, captioned per frame |
| `sheet.png` | Proof sheet: the supplied reference crop beside the actual folded clay torso, expressive head shots, verdict lines |
| `metrics.json` | Build report, arc candidates, every check and per-frame measurement, input hashes |
| `renders/` | The preview frames (`front/`, `quarter/`), `fold_front.png` and `heads/` |
| `work/` | Stage configuration, input capture, stage reports and logs |

## Scene changes

The output keeps the input rig's XYZ Euler schema (`pose_control_schema` on the rig). The original action is not modified; it stays in the file with a fake user, and assigning it again restores the input's frames 1 and 2. The new rig action `<original>.motion` keys all 53 pose bones. A new shape-key action keys only the expression keys the motion uses; the other expression keys stay free sliders, and the MPFB body-shape keys keep their values. No constraints or drivers are added. The scene range is `frame_start .. frame_end - 1`, so playback loops without a repeated frame. Metadata (original action name and fingerprint, motion action names, chosen arc, fold frame) is stored as JSON in the rig property `human_motion`.

Default timeline at 24 fps (168 frames):

| Frames | Content |
| --- | --- |
| 1 to 8 | neutral (exactly the input's frame 1) |
| 8 to 38, 16 to 44 | right arm folds under, then the left arm folds over it |
| 44 to 52 | fold hold; frame 48 is exactly the input's frame 2 (no yaw, all expression keys at zero) |
| 52 to 120 | head yaw to +20 degrees (towards his left) and -14 degrees, 35 % on `neck_01` and 65 % on `head`; left-eye blink at 60, right-eye blink at 82, both eyes at 110; speech keys 54 to 99 (jawOpen at most 0.26), smile 104 to 116 |
| 124 to 150, 130 to 158 | left arm unfolds first, then the right |
| 158 to 168 | neutral; frame 168 equals frame 1 |

## Arm path

Poses are composed as quaternions and keyed as Euler values on the branch nearest the previous key, so every key-to-key segment takes the short way round. The end keys reuse the input's Euler values exactly. After keying, the build evaluates each bone's F-curves at every frame and adds a key wherever the interpolated rotation departs from the planned path by more than `path_tolerance_deg` (2 degrees).

The planned path for each side, with path parameter `u` from 0 (neutral) to 1 (fold):

- upper arm: shortest slerp from neutral to fold, plus a shoulder swing of `lift_deg * sin(pi u)` about armature X (elbow forward) and `outward_deg * sin(pi u)` about armature Y (elbow away from the torso);
- lower arm: the fold rotation is split into swing (elbow flexion) and twist about the bone's own axis (forearm twist); the swing follows smoothstep(u) plus `extra_flex_deg * sin(pi u)`, and the twist starts at `twist_start`;
- fingers curl after `digit_start`;
- unfolding replays the same path backwards.

Arc variants are pre-registered in `MotionConfig.arc_candidates` and tried in order on every arm-motion frame; the first one that adds no crossings over the input baseline is kept. A direct shortest-slerp path with no lift is always measured as a control. Measured on the Commander transfer (smallest hand-to-torso clearance while a hand is still sweeping in, path progress below 0.85):

| Path | New crossings | Clearance L / R |
| --- | --- | --- |
| direct shortest slerp (control) | 0 | 85 / 30 mm |
| `raise-fold` (lift 30, out 12, twist after 0.3, fingers after 0.5), kept | 0 | 109 / 65 mm |
| `front-sweep` (lift 25, out 12, elbow opened 10 degrees mid-path) | 0 | 128 / 82 mm |

An earlier trial in which elbow flexion led the shoulder (flexion complete at 70 % of the window) drove the right hand into the abdomen: up to 146 extra `hand_r|torso` crossing pairs late in the fold. Elbow flexion therefore no longer leads in the defaults. `front-sweep` keeps the hands lower, in front of the belly; `raise-fold` keeps them higher, which reads more like a person crossing their arms.

## Checks on the reopened file

`blender_assess.py` opens the saved file, captures the start, fold and loop-end frames before touching anything, and never saves. Rules are in `criteria.py` and are unit-tested.

- **Reopen equality.** Evaluated skin and parts at frames 1, 48 and 168 equal the input's evaluated frames 1, 2 and 1 within `reopen_tolerance_m` (1e-5 m, raw maximum, never rounded); bone matrices within 1e-6; expression keys at zero; all shape-key values equal to the input's.
- **Original action.** Same name, curve count and keyframe hash as the input action; fake user set; not the assigned action.
- **Editable controls.** Each of the 53 expression keys and each of the 53 pose bones is probed with its F-curves muted in memory: the key at 1.0, or the bone rotated by 0.15 rad, must move the skin, with no drivers, constraints, mutes or rotation locks.
- **Arm crossings.** On every frame, exact polygon overlaps between non-adjacent regions with the rules of `scratch/human-lab/fold-fit/evaluate.py` (vertex region from the largest deform weight, polygon region by majority, polygons sharing a vertex excluded, torso-upperarm, upperarm-lowerarm and lowerarm-hand on one side treated as adjacent). This covers hands and forearms against the torso and against the other arm. A frame fails when any pair exceeds the larger of the input's neutral and fold counts. With `--evaluator`, `evaluate.measure` runs at the fold frame and its crossing dictionary must equal ours.
- **Neck.** Triangles touching vertices with at least 0.05 `neck_01` weight; an edge tears at a length ratio to neutral of 2.0 or more, or 0.5 or less. A frame fails with more tears or folded triangles than the input fold.
- **Face under pose.** On every frame with yaw or a key: blink keys at 0.95 or more close their eye by at least 60 % (eye identity found from the isolated key at rest), the other eye closes by at most 15 %, and an eye without its key closes by at most 15 % (so speech and smile keys do not shut the eyes). Skin weighted only to `head` must match, in head space, the same key values evaluated at rest within 0.1 mm. The pose must add no eye or teeth crossings through visible skin (human_transfer's front visibility mask) beyond those of the same keys at rest; hidden-pocket changes are reported.
- **Path.** Interpolated rotations stay within 2 degrees of the planned path, and no bone turns more than 12 degrees between frames.
- **Joint ranges.** Elbow angle between the segment directions stays below the calibrated 2.3 rad, and forearm twist stays within 1 rad or the fold's own twist.

## Commander result

`scratch/human-lab/motion/` from `transfer/commander`: all checks pass (run time 99 s).

| Measurement | Value |
| --- | --- |
| reopen error at start / fold / loop end | 0 / 0 / 0 m |
| new non-adjacent crossings over 168 frames | 0 (the fold's own 21 `hand_r|lowerarm_l` pairs are the only crossings, frames 44 to 124) |
| crossing parity with fold-fit `evaluate.py` at the fold | identical (`hand_r|lowerarm_l`: 21) |
| neck tears / folded triangles | 0 / 0; largest edge stretch 1.44 at frame 104 (input fold alone: 1.42) |
| blink closure (keyed eye / other eye) | 0.94 / below 0.01; both eyes at frame 110: 1.0 |
| eye closure caused by speech or smile keys | at most 0.06 |
| rigid-head residual under yaw | 0.0002 mm |
| eye/teeth crossings added by the pose | visible 0, hidden 6 (at most) |
| path deviation / largest step | 1.86 degrees / 5.3 degrees per frame |
| elbow angle at fold L / R; forearm twist at fold R | 87 / 94 degrees; 0.30 rad |
| editable controls | 53 expression keys (smallest response 2.3 mm), 53 bones |

## Tests

```sh
cd $M
PYTHONPATH=scratch/human-lab/transfer/pytest-shim:tools \
  $T/venv/bin/python -m pytest -q tests/test_human_motion*.py
```

The tests cover the quaternion and Euler conversions against Blender's XYZ convention, the plan (exact endpoints, short key segments, the lifted arc against direct slerp, flexion before twist, side order, yaw split, blink and speech schedules), the region and crossing rules, every pass/fail rule, configuration validation, the output-directory contract, the GIF and the sheet. The Blender stages are verified by the real run above.

## Known limits

- The donor's keys themselves add eye and teeth triangle overlaps with the head skin: from 1637 to 2072 for the eyes during blinks and from 372 to 619 for the mouth parts during speech and smile, counting hidden pockets. The transfer audit tests isolated keys only; these combinations were not reviewed as visible defects beyond the renders.
- Under head yaw the lower jaw line, which is partly weighted to `neck_01`, lags the head by up to about 14 mm (95th percentile of head-space displacement in the face region). The same sag is visible in the transfer's own 30-degree yaw render.
- The fold keeps the input's open defects: the left hand stops about 38 mm short of the right upper arm, and the right hand and left forearm overlap in 21 polygon pairs.
- The wrists do not move; fingers stay open until halfway through the fold, so the approaching hands look flat.
- Crossings are counted at whole frames only. Subframe motion blur or a different frame rate needs a new run.
- The world-axis shoulder swing assumes the clavicles and spine are unposed, which holds for the MPFB transfer rig.
- GIF frame delays are in 10 ms units, so the 24 fps loop plays at 25 fps (40 ms per frame).
