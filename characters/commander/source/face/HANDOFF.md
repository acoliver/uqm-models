# Commander t6 head: integration contract (NOT_DELIVERABLE)

Paths are under `tmp/3d/scratch/commander_wrap/under_biceps_contract/work/commander_human_rebuild_20261111/face/` (`F/`).
Nothing here is an export, promotion or install. No hair work: the scalp hair is painted into `hero_face.png`; the source has no hair object.

## What was built

| Item | Path |
|---|---|
| Saved isolated head assembly | `F/commander_t6_head_assembly_NOT_DELIVERABLE.blend` |
| Machine-readable contract (landmarks, camera, look, key names) | `F/head_contract.json` (also stored as custom property `t6_contract` on `T6_HEAD_ROOT`) |
| Interface module for the body worker | `F/scripts/t6_head_interface.py` |
| Rebuild script (read-only append from source, writes only `F/`) | `F/scripts/build_head_assembly.py` |
| Source-vs-assembly check | `F/scripts/verify_assembly.py` -> `F/verify_assembly.json` |
| Speech motion (recomputed from the original code) | `F/scripts/speech_tracks.py` -> `F/speech_tracks.json`, `speech_tracks_summary.json` |

## Source head objects

Source: `tmp/3d/scratch/ictf/cmd/head.blend` (sha256 `1e4ec522a1316bfc...`), produced by `tmp/rd-uqm/tools/ict_face.py show` (the t6 render set).

The assembly appends, unmodified: mesh object `ICT.head` (23,823 vertices, 23,884 polygons, 54 key blocks including Basis), six materials (`skin`, `socket`, `gums`, `teeth`, `eye`, `lash`), UV layers `UVMap` and `photo`, point attribute `photo_w`, custom property `ict_index`, the SUN lights `key` and `fill`, world `w`, and the camera data `front` (85 mm, 36 mm sensor). The original `hero_face.png` bytes are packed into the blend (sha256 equal to the source file). `ICT.head` is parented to the empty `T6_HEAD_ROOT`.

`verify_assembly.py` compares against the source file: topology, vertex coordinates, every key block's coordinates (max diff 0.0), key names and relative-key links, both UV layers, `photo_w`, per-polygon material index, `ict_index`, packed texture bytes and every material's Principled settings and node links. All equal.

## Neutral expression

All 53 expression keys at 0.0 (Basis only), as saved in the source. `t6_head_interface.set_expression(root, {...})` sets named keys and zeroes the others. The ARKit `_L` keys act on the +X side of the head (the `eyeBlink_L` deformation sits at +x).

## Shape keys (54 blocks, all kept)

Basis, browDown_L/R, browInnerUp_L/R, browOuterUp_L/R, cheekPuff_L/R, cheekSquint_L/R, eyeBlink_L/R, eyeLookDown_L/R, eyeLookIn_L/R, eyeLookOut_L/R, eyeLookUp_L/R, eyeSquint_L/R, eyeWide_L/R, jawForward, jawLeft, jawOpen, jawRight, mouthClose, mouthDimple_L/R, mouthFrown_L/R, mouthFunnel, mouthLeft, mouthLowerDown_L/R, mouthPress_L/R, mouthPucker, mouthRight, mouthRollLower, mouthRollUpper, mouthShrugLower, mouthShrugUpper, mouthSmile_L/R, mouthStretch_L/R, mouthUpperUp_L/R, noseSneer_L/R.

The Nov-5 exporter (`ict_export.py`) combined these into seven viseme keys, `jawOpen` and `blink`, and deleted the originals. This assembly keeps the originals. The viseme and blink mixes are expressed as weights on those keys (`speech_tracks.json`, key order in its `keys` array), so a rig that needs the old viseme names can map them with the table in `speech_tracks.py` (`COMBOS`).

## Render, material and colour-management settings (target look)

These are required for the t6 appearance. The skin and eye materials carry emission 0.55 and were tuned to this lighting and transform.

- Engine `BLENDER_EEVEE_NEXT`, 64 samples, 768 x 768.
- View transform **AgX**, look None, exposure 0, gamma 1, display sRGB.
- World `w`: colour (0.25, 0.25, 0.27), strength 1.0.
- Lights: SUN `key` energy 1.6, rotation (60, 0, -30) degrees; SUN `fill` energy 0.6, rotation (70, 0, 40) degrees. Sun direction does not depend on position, so these hold at any head location. In the source they sit at the origin.
- Skin and eye materials: Principled, Base Color and Emission Color both fed by Mix(`photo_w`: fallback skin colour -> `hero_face.png` through UV `photo`), Emission Strength 0.55, Roughness 0.55 (eye 0.10). `socket`, `gums`, `teeth`, `lash` are plain colours, emission 0.
- Cameras: `t6_cam_front` and `t6_cam_q35` (85 mm perspective, radius 0.9 m from face-bbox centre (0.000122, -0.048731, -0.018022), q35 at yaw 30 degrees). The camera saved in the source blend is the last (q35) shot, so these two are reconstructed from the recipe and the reconstruction error against the geometry is 5e-9 m.

`t6_head_interface.apply_t6_look(scene)` applies engine, transform, world and lights.

## Anatomical landmarks (head-local metres, +Z up, subject faces -Y)

| Landmark | Value |
|---|---|
| Eyeball centre, +X side | (0.03221, -0.08142, 0.03581) |
| Eyeball centre, -X side | (-0.03196, -0.08154, 0.03552) |
| Iris centres | (+0.03223, -0.08153, 0.03579) / (-0.03199, -0.08164, 0.03550) |
| **Eye midpoint** (placement origin) | (0.000124, -0.081478, 0.035662) |
| Interocular distance (eyeball centres) | 0.06417 m |
| Nose tip | (0.000006, -0.13662, -0.00370) |
| Mouth socket centre | (0.00008, -0.08246, -0.02774) |
| Teeth bounding box | x +-0.0344, y -0.1080..-0.0481, z -0.0598..-0.0037 |
| Chin, lowest midline z | -0.04760 |
| Top of the head | z = +0.1481 |
| Face-part bounding box | x +-0.0933, y -0.1366..0.0392, z -0.1566..0.1205 |
| Whole mesh bounding box | x +-0.1277, y -0.1366..0.1076, z -0.1905..0.1481 |

Neck: the ICT head-and-neck shell continues below the chin into a shoulder bust (visible in every render) whose lowest rim is at z = -0.1905. `head_contract.json` lists a cross-section every 1 cm from the chin down: centre, half width x, half depth y, vertex count and the midline front/back y. Neck width is flat at about 0.128 m between z = -0.048 and -0.068, and the shell widens into the trapezius from z = -0.078 downward (front midline y moves from -0.104 to -0.060 between z = -0.078 and -0.088). The bust is part of the source mesh and carries the photo's collar shadow in its texture region; the body worker owns where the head is cut or blended into the MPFB neck. Nothing was trimmed or reweighted here.

## Uniform-transform interface

Move only `T6_HEAD_ROOT`. Allowed: translation, rotation about Z, one uniform scale. `place_uniform(root, eye_mid_world, scale, yaw_deg)` puts the eye-midpoint landmark at the world point you give and rejects non-positive scale. No per-axis scale, no edits to `ICT.head` vertices or key blocks. The earlier attached states used a fixed uniform scale of 1.15 baked into key coordinates; here the scale stays on the root and the keys stay in source units.

```python
import sys; sys.path.insert(0, "<F>/scripts")
import t6_head_interface as t6
root = t6.append_head("<F>/commander_t6_head_assembly_NOT_DELIVERABLE.blend", link_recipe=True)
t6.apply_t6_look(bpy.context.scene)
t6.place_uniform(root, eye_mid_world=(0.0, -0.05, 1.62), scale=1.15, yaw_deg=0)
```

## Lighting note

Rendering the head under the body scene's lights and Standard transform will not reproduce t6. Use the t6 lights, world and AgX for any appearance comparison. A second, labelled check under the common neutral area-light rig (95/40/60 W, grey world, same 85 mm camera) is in `F/renders/neutral_*`.

## Evidence (fresh renders from the saved assembly, through the interface module)

| Evidence | Path |
|---|---|
| t6 recipe stills (front, open, ee, blink, q35) | `F/renders/t6_*.png` |
| Pixel comparison to the original `ictf/cmd/t6_*.png` | `F/compare_t6_originals.json`: all five identical (mean abs 0, max 0) |
| Speech clip, front, 640 px, 24 fps, 181 frames, original voice line `commander-001.ogg` | `F/commander_t6_speech_front_NOT_DELIVERABLE.mp4` (frames in `F/speech_frames_front/`, check in `F/video_check.json`) |
| Representative frames front (rest, funnel 46, vowel 60, closure 113, open 160, end 172) | `F/sheets/representative_front.jpg` |
| Representative frames quarter, 768 px | `F/sheets/representative_q35.jpg`, frames in `F/speech_q35_stills/` |
| Second check, common neutral area lights (NOT the target look) | `F/renders/neutral_standard_{front,q35,open}.png`, `F/renders/neutral_agx_{front,q35}.png` |
| Source/assembly equality | `F/verify_assembly.json` (PASS) |
| Inputs unchanged | `F/preservation_check.json` (46 of 46) |

## Speech motion provenance

The Nov-5 clip is `ictf/vroot/commander/video.mp4`, built from `comm_video.py` driving the exported glb. Its audio analysis, viseme tracks, gains and blink track are reproduced exactly in `speech_tracks.py` (voice `commander-001.ogg`, 24 fps, seed 7), and the weights are put on this head's ARKit keys with the `ict_export.py` mix table. One value is not recoverable: the `--jaw` argument of the original export. The exporter default 0.3 is used (peak jawOpen weight 0.26). The original used baked-texture glb morph targets and a body camera; this proof renders the t6 head with the t6 look instead.

## Visual result

- Neutral front and quarter match the original t6 renders pixel for pixel. The face reads as the human t6 face: lined brow, blue-grey eyes, stubble, closed relaxed lips.
- Speech: lips part moderately, a dark mouth cavity appears, the upper teeth stay one rigid row, the lower lip moves with the jaw, lips close on the p/b/m dip (frame 113) and the face returns to rest. No baby-eating gape at the peak (frame 160). Blinks at frames 20-21 and 135-136 close both lids with skin-coloured lids. I judge the mouth acceptable on the front and quarter frames above; I did not find a grotesque frame in the sheets, but I only inspected representative frames and the first 30, not all 181.
- Common neutral lights (second check): same identity and texture, but hotter orange highlights on forehead and cheek and more specular sheen than t6. This confirms the source lighting is part of the look.

## Limitations

- Quarter view carries t6 texture defects: dark smears at the temple and ear, a pale patch on the cheekbone, hard shadow edge on the neck from the projected collar. Present in the original t6_q35.png as well; not corrected because t6 is the authoritative look.
- The head shell includes the shoulder bust with the photo collar shadow; the body integration has to cut or blend it.
- Teeth are plain grey-cream (0.62, 0.56, 0.45) and read slightly dull at the open frames.
- Scalp hair is texture only, and there is no hair geometry to hide.
- Lids close by the ICT eyeBlink keys over the packed photo skin; closed lids were looked at only at sheet scale.
- Nothing was exported, promoted, installed, committed or pushed. No attachment to c23 or to the body was attempted.
