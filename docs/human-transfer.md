# Face transfer onto a continuous body head

`tools/human_transfer` is the human face-transfer path used by `tools/build_character.py`. Full builds have one assembly path, the continuous transfer. The retired `tools/human_assembly` cut the body's head off and bridged a donor head onto the neck. This tool keeps the body's whole surface instead. It deforms the face region of the rigged body (for example an MPFB `Human.body`) into the shape of a fitted, keyed donor face (for example the ICT FaceKit head written by `human_face`). It then copies the donor's expression keys onto the body mesh. The neck, the skin weights, the rig and its action are those of the input body, so the output has no seam, bridge surface or second neck.

## Run

```sh
M="${UQM_MODELS_ROOT:-$PWD}"
T="${UQM_LOCAL_TOOLS:-$(dirname "$M")/3d}"
cd "$M"
PYTHONPATH="$M/tools" OMP_NUM_THREADS=2 nice -n 10 "$T/venv/bin/python" -m human_transfer.cli \
  --body scratch/human-lab/commander-result/body/Body.blend \
  --face scratch/human-lab/commander-result/face/Face.blend \
  --output-dir scratch/human-lab/transfer/commander \
  --reference characters/races/commander/hero.png \
  --detector "$T/models/mediapipe/face_landmarker.task" \
  --blender "$T/blender/blender" --blender-user-resources "$T/blender_user"
```

`scratch/human-lab/transfer/run-commander.sh` contains the same command. Inputs are only read, and their SHA-256 values are checked again at the end. The output directory must be new or empty, and it may not contain an input. Each Blender stage runs in background mode with `--threads 2`. `--config FILE.json` overrides any field of `human_transfer.config.TransferConfig`. Unknown keys and invalid values are rejected.

Outputs:

| Path | Content |
| --- | --- |
| `Human.blend` | Input body scene with fitted face, 53 donor keys at zero, donor eyes/teeth/gums joined and weighted to `head` |
| `transfer-report.json` | Landmark pairs, alignment, rim correspondence, warp steps, fit gaps, key-transfer counts, input hashes |
| `audit.json` | Checks and measurements made in a fresh Blender process on the saved file |
| `renders/` | Grey-clay Workbench renders: upper body, fold (frame 2), head views, yaw, blinks, jaw, funnel and combined poses |
| `comparison.png` | Concept crops, input head, all renders and the audit verdict on one sheet |
| `work/` | Extracted arrays, detection renders, landmarks and per-stage logs |

## Scene contract

The body needs a mesh with an identity world matrix (`body_mesh`, default `Human.body`), an armature (`rig`, with a `head` bone), a skin vertex group (`skin_group`, default `body`) and deform groups that mark the movable face (`fit_groups`, default `head`). Vertices outside the skin group are hidden helpers. They are deleted together with the mask modifier that hid them, so the saved mesh contains only the skin and the donor parts. The skin keeps its vertex order, polygons, weights and existing shape keys. Every key block receives the same rest displacement, so the body's own macro mix is preserved. Only skin weighted to the fit groups moves. Ears (`protect_groups`) may move with the smooth field, but they never seek the donor surface.

The donor is a mesh (`face_mesh`, default `ICT.head`) whose largest connected component is the skin and whose keys are relative to its basis. Two inclusive vertex ranges must be configured: `donor_fit_range` marks the face surface used as the shape target, and `donor_mouth_interior_range` marks the mouth interior behind the lips. The defaults are ICT FaceKit's `face` and `socket` ranges. Every other connected component (eyeballs, teeth, gums) becomes an accessory part. These parts are carried by the alignment and receive the donor's key deltas.

## Method

1. **Landmarks.** MediaPipe's 468-point face mesh is detected on orthographic grey front renders of both heads. Points on the iris, the inner lip ring, the hairline and the face oval are dropped because a front pick there can land on the wrong surface. Each remaining point maps to the front-most vertex under it. A robust proper similarity transform (scale, rotation, translation; no reflection) aligns the donor to the body.
2. **Openings.** Recipient visibility is ray-cast from seven directions around the front, with the body's eye helpers as occluders. Pockets behind the eyelids and lips are hidden skin near the eye and mouth landmarks. Each opening gets two ordered rings, the first hidden ring and the first visible ring. On the donor, the eye rings are the skin's hole loop and the next ring outward. The mouth rings are the first mouth-interior ring and the face ring bordering it. Each ring is split at its extreme-X corners into upper and lower paths and matched by normalised arc length, so a nearly closed mouth keeps its upper and lower lips apart.
3. **Injective warp.** The face region moves by a composed series of Gaussian RBF displacement fields, with kernel widths from 40 mm to 5 mm. The controls are landmark pairs, rim pairs, facing closest points on the donor face (restricted to `face_depth` behind the eyes) and zero anchors on fixed skin near the region. Each step is scaled so that its largest Jacobian norm, sampled at every free vertex and edge midpoint and inflated by `lipschitz_margin`, stays at `max_lipschitz` (0.3). A step with Lipschitz constant below one cannot make two surfaces pass through each other. Lips, eyelid pockets and nostrils therefore move together. An earlier per-vertex snapping version produced crossed lips and torn lids, and the reopened audit caught them.
4. **Keys.** For each key, region vertices with a facing donor surface within 3 mm take the barycentric donor delta. Rim vertices take the delta of their arc-length partner, and the rest of the region (hidden pockets, unmatched areas) is a harmonic fill. Outside the region the delta is exactly zero.

## Audit

`blender_audit.py` opens the saved file in a new Blender process. It changes poses and key values in memory only and never saves. The audit checks:

- helpers removed, one armature path, skin topology (vertices and polygon edges) identical to the input, and no boundary or non-manifold edges;
- neutral rest equals input rest plus the reported displacement, with no folded triangles and no new self-intersections in the head region;
- each blink closes one eye: the visible lid aperture closes by at least 60 % and at most 30 % of that eye's neutral visible eyeball stays visible, while the other eye and the mouth stay still;
- `jawOpen` and `mouthFunnel` move the lips, and the eye regions move no more than the donor's own key moves them (+0.5 mm);
- the rig action fingerprint and frames 1 and 2 (the fitted reference pose) match the input exactly outside the face region;
- a 30-degree head yaw deforms the head as one surface, without folded triangles.

Pass/fail rules live in `criteria.py` and are unit-tested. The standalone CLI gates on the reopened audit just as the full builder does: it requires `human-transfer-audit-v1` with exactly 17 checks, every check and the top-level verdict passing, and exactly one key-bearing check reporting 53 expression keys. The gate runs after the comparison sheet is composed, so a failed, malformed or missing audit still leaves `audit.json`, the renders, the sheet and the stage logs in the output directory while the CLI exits nonzero with an error naming the failing checks or the malformed field. The audit's measurements establish mesh integrity and isolated expression motion. Likeness, clearance under extreme combined keys and runtime export need visual review and separate tests.

## Tests

```sh
cd $M
PYTHONPATH=tools $T/venv/bin/python -m pytest -q tests/test_human_transfer*.py
```

The venv has no pytest. In this checkout, `scratch/human-lab/transfer/pytest-shim` links the system pytest so the tests can run with the venv's numpy and scipy (prefix the command with `PYTHONPATH=scratch/human-lab/transfer/pytest-shim:tools`). The tests cover the geometry primitives, rim detection and matching, warp injectivity on separated sheets, key transfer, the configuration and CLI contracts, the audit criteria and the sheet.

## Known limits

- Fit accuracy is limited by the warp's smoothness. The reported surface gap and the landmark and rim gaps are in `transfer-report.json`. Fine donor detail smaller than about 5 mm is approximated, not copied.
- The donor eye-hole ring lies about 7 mm behind the body's lid margin. The body's lids are pulled back to meet it, and the lid fold shows some faceting in close-ups, most visibly during a blink.
- Teeth and gums are the donor's, placed by the alignment. With the mouth closed they sit behind the lips. Combined extreme keys were not collision-tested against them.
- Landmark detection depends on the grey front renders. A body head that MediaPipe cannot detect stops the run.
- The tool treats ICT FaceKit's vertex ranges as configuration. Another donor needs its own `donor_fit_range` and `donor_mouth_interior_range`.
