# Commander speech with waist and grip corrections

## Deliverables

- [Live Blender scene](Commander_Speaking.blend): both corrections embedded as native geometry nodes on the staged editable rig. The original voice strip references the existing project OGG. The [dependency audit](evidence/scene_dependencies.json) found all eight used images packed and no linked libraries.
- [Matched waist and grip sheet](before_after.jpg): full 1280 × 720 speech-camera frames at F161, and a matched F001 grip detail rendered at 400% in the same camera (758 × 461 raw crop per side). The F161 before still in `waist_tailor_01` exactly matches the prior sequence at that frame. Opened the sheet in Gwenview on `DISPLAY=:0`.
- [Speech movie](Commander_Speaking.mp4): decoded and verified.

## Render and review

Opened `../speech_finish_motion_02/Commander_Speaking.blend`, ran `apply_waist(scene)` first and then `apply_hand(scene)` with the published `grip_field.npz`. Inspected the [first full combined still](evidence/combined_f001.png.look.jpg) and [eight speech poses](evidence/raw_pose_review.jpg) with `races/look.py`. The sheet shows more continuous shirt between the arms and belt, a narrower upper hip, and a less bulky palm with clearer fingers. The thumb remains partly hidden and lightly seated.

Blender 4.5.15 LTS, unchanged EEVEE 64 samples, 1280 × 720, 24 fps, two threads under `nice -n 10`. Movie source images are full independent renders from the reopened combined blend; no prior pixels are used in the delivered sequence.

Exact-reuse test at row 396 failed. Across full renders F001, F021, F044, F061, F092, F136, F161 and F182, the upper portion differed from prior images at 46 to 54 pixels (1 channel level maximum). The lower combined portion differed from F001 at 1,232 to 2,494 pixels per changed pose (2 levels maximum). The lower portion of 181/182 prior frames also differed from prior F001 (up to 2,595 pixels and 2 levels). Some differences reached the bottom image row, so moving the horizontal split would not make a nonempty lower strip exact in the tested poses. See the [pixel audit](evidence/pixel_gate.json) and [residual coordinates](evidence/pixel_residual_localization.json).

## Reopened live geometry

The [saved-scene audit](evidence/scene_check.json) compares the reopened combined blend with the exact staged source.

- F161 buckle height 1150.0 → 1108.0 mm in torso-local Z; image Y 600.4 → 630.2 px from the top. Upper-hip width 446.4 → 418.0 mm at shared height. Ribcage shirt width 428.9 mm unchanged.
- F161 grip changed 6,381 vertices, maximum 16.42 mm; zero measured body displacement outside the right hand. Across eight poses, maximum combined body and local garment drift relative to F161 measured 2.2332 and 0 mm respectively.
- Sampled evaluated head, camera, and rig matched the source exactly. All tracked speech-key values matched the source at all 182 frames. F182 `jawOpen=0`, `mouthClose≈0.12`, and all other tracked mouth poses zero. The uncompressed F182 crop showed closed lips and no visible teeth.
- The underlying body polygon topology is identical. Blender retessellated 156 triangle rows in the edited hand. At F161 the evaluated meshes had zero right-hand/biceps and zero interdigit crossings by the local BVH check; right-hand-incident triangle pairs changed from 156 to 136. Distinct local polygon pairs: 97 → 86 (0 new IDs).
- Median grip-pad gap to the left upper-arm skin at F161, before → after:

| Digit | Median gap (mm) | Samples within 2 mm |
|---|---:|---:|
| Thumb | 24.90 → 24.40 | 10 → 3 |
| Index | 4.65 → 2.86 | 31 → 113 |
| Middle | 11.07 → 4.54 | 2 → 20 |
| Ring | 12.75 → 4.74 | 0 → 49 |
| Little | 4.93 → 1.79 | 13 → 195 |

See [live scene measurements](evidence/scene_check.json) for sampled waist clearances, pose checks, and the original strip path.

The [regional drift audit](evidence/static_geometry.json) found zero movement in the right hand and both forearm groups across the eight sampled frames. The camera and garment transforms were constant. The 2.23 mm peak body motion was at a neck-region `DEF-spine.006` vertex and is identical in source and combined scenes.

A separate [full live-scene sweep](evidence/held_shot.json) checked all 182 frames. The camera and garment transforms, garment meshes, and 10,031 selected folded-arm vertices were identical throughout.

## Encoded movie

The [raw sequence audit](evidence/render_sequence.json) verified all 182 full frames were opaque and correctly sized. The mouth crop was RGB-identical to its source in 182/182 frames.

- Prior `compose_video.py` encoded H.264/AAC from `frames/f0001.png` to `f0182.png`, with `commander-001.ogg` at frame 1. All 182 frames decoded at 24 fps, 1280 × 720, 7.583 s. Worst frame-mean absolute channel difference versus source renders: 1.681/255. Maximum mean inter-frame face change: 2.274/255.
- On every decoded frame, both edited regions were closer to the combined render than to the original speech frames. Worst frame-mean absolute channel error in the edited regions: grip 1.983/255, waist 1.820/255.
- Original voice versus decoded movie audio at 16 kHz mono: correlation 0.991201, best offset -23.25 ms (0.56 frame), source 7.346 s, decoded 7.595 s. This verifies preservation against the source waveform, not a phoneme-level lip-sync assessment.
- [Decoded final mouth crop](evidence/decoded_f182.png.closed_lips.look.jpg): visually checked closed, with no teeth or oral gap visible.

See [video decoder](evidence/video_check.json), [audio decoder](evidence/audio_check.json), and [edited-region checks](evidence/movie_regions.json).

The [decoded audio tail check](evidence/audio_tail.json) measured a final-frame peak of 0 full scale. The mono 16 kHz decoded samples matched the prior movie sample for sample.

## Scope and preservation

Geometry checks apply to the staged folded speech pose and sampled frames. Local intersection and radial-clearance checks do not certify arbitrary poses, full-surface containment, pressure contact, or watertight clothing. Inherited local overlap and highlights remain possible. The shot preserves the staged face, camera, and animation; it does not re-author lip-sync, face anatomy, or off-camera trousers.

The [render log](evidence/full_render.log) records the full-shot PNG outputs. The [build script](build.py), [render harness](render.py), and [final verification script](finalize.sh) record how the files were produced and checked.

Original inputs were read only. See [input hashes](evidence/inputs.sha256) and, after final verification, [output hashes](evidence/deliverables.sha256). No asset installation, model export, commit, or push.
