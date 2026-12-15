---
name: uqm-comm-remaster
description: Apply reusable character-articulation and character-likeness-and-rendering workflows to Star Control II / Ur-Quan Masters comm portraits using the standalone uqm-models tree, its race assets, Commander trial sources and external work assets.
---

# UQM comm-remaster project adapter

This skill maps reusable character workflows to this project. It does not prescribe character anatomy, rig coordinates or successful pose parameters.

## Reusable skills

Read the relevant sibling skill before implementation:
- `../character-articulation/SKILL.md`: neutral geometry, skeleton fitting, skinning, limbs, hands, contacts, clothing and anatomical validation.
- `../character-likeness-and-rendering/SKILL.md`: likeness, facial geometry, mouths, texture projection, materials, staging and exported-asset review.

Resolve these paths relative to this skill's directory. If newly created skills are not yet exposed by the activation tool, read their files directly.

## Project discovery

Resolve `M` as the directory containing this skill's `skills/` parent; do not infer an `rd-uqm` or `scratch` checkout:
- `M/characters/races/<race>/`: race assets. `hero.png`, models, animation data and review outputs live with that race.
- `M/characters/commander/source/`: imported Commander source scenes and procedure-specific trial inputs.
- `M/tools/`, `M/recipes/` and `M/docs/`: standalone tools, repeatable procedures and their external dependency notes.
- The project checkout may provide original sprites and dialogue at `sc2/content/base/comm/<race>/`, and recordings at `sc2/content/addons/3dovoice/<race>/`; these are external inputs, not guaranteed beneath M.

Supply external Python/Blender environments, work directories and source media explicitly. Inspect installed versions and imports before choosing tools or installing dependencies. Do not assume `tmp/3d/venv`, `tmp/3d/blender`, a gallery checkout or a scratch worktree exists. Check script entry points and arguments before invoking them.

## Recover the character's state

Read `tmp/3d/races/USER_FEEDBACK.md` and the relevant character brief/configuration. Read `tmp/3d/races/REVIEW_BRIEF.md` before reviewing outputs. Character-specific experiment paths and status belong in project records, not in these skills.

Project-specific state records are external to M and may not exist in every checkout. When the project supplies a character `STATUS.md`, review brief or work-log index, read its latest validated state before continuing. Treat timestamps and validation evidence as authoritative; old labels such as "latest" or "current" describe only their recorded moment. Do not claim another worker's in-flight experiment has passed. Research notes are also optional external inputs; verify tool availability, dependencies and performance claims against the current environment.

## Pipeline integration

Work on a copy or isolated experiment directory until review permits replacement of official assets.

1. Compare the sprite, concept, talk animation and character brief. Generate neutral articulated-body references separately from the final posed composition.
2. Audit the reference views before an expensive shape build. Existing batch entry point: `tools/batch_models.py`.
3. Build and validate geometry and articulation using the reusable skills. Inspect the current implementations of `build_human.py`, `pose_rig.py`, `pose_check.py`, `wrap_body.py` and related tools as needed. Experimental tools are not automatically production-ready.
4. Configure per-character `anim.json` and `scene.json`. `tools/comm_video.py` handles scene construction and speech animation. Validate region selection, hinge placement and speaker assignments on the actual model.
5. Preview representative stills before a full video. Existing helpers include `render_views.py`, `front_grid.py`, `review_frames.py`, `compose_video.py` and the race-local queue scripts. Check their current usage.
6. Review the exported model in a clean scene, then quiet/loud speech frames and the whole clip. Compare actual framing and support relationships with the game portrait.
7. Keep generated work in an explicit external work directory. Promote assets only after their approval gates. `tools/build_gallery.py` requires an explicit `--gallery-dir` outside M and cannot write into `M/characters/`. Commit or publish only when authorized; review repository status and changes first.

Common character files include `sprite_4x.png`, `hero.png`, `turnaround.png`, `model.glb`, `game_anims.json`, `game_regions.png`, `anim.json`, `scene.json`, `video.json`, `video.blend`, `video.mp4` and review JSON. Human builds may also have `human.json` and `human.blend`. Check timestamps and provenance before treating any of them as current.

## UQM review requirements

- Count parts against the original art, including mouths and speaking instances. Preserve species-specific speech behavior.
- Trace limb continuity from the extremity to its root in clay and textured views.
- Examine moving appendages with their neighboring clothes, feathers and body surfaces.
- Check a geometric mouth opening, rigid teeth and appropriate eyelid motion where those features exist.
- Compare silhouette, materials, camera framing and foreground/background relationships.
- High-severity anatomy, attachment or mouth defects fail review regardless of a numeric score.
- Inspect evidence yourself before accepting a delegated review. Record unresolved defects explicitly.

Use `tmp/3d/races/look.py` to generate fresh reduced images and focused crops. Read images after generation completes, one at a time. Whole-frame images establish composition; close-ups establish local continuity and deformation.

## Safe operation

Use `nice -n 10` for heavy work on the shared machine. Give long commands an explicit timeout, emit periodic progress where needed, and track owned numeric PIDs or managed jobs. Do not assume a previous session's timeout ceiling remains current. Put directory changes before background launches on separate lines. Never use broad `pkill -f`; verify process ownership and working directory before stopping an owned job.

Preserve user files, accepted assets and useful experiment evidence. Clean up only identified disposable files and owned processes. Do not clear unrelated caches or delete an entire scratch tree containing retained evidence.

## Updating the knowledge

For each lesson, ask whether it applies to another character with different geometry and bone names. Put general methods, preconditions and validation procedures in the reusable skills. Put local measurements, source paths, parameter values, failed trials and approval state in the character work log. Keep project-specific paths and outcomes out of reusable skills.
