# UQM character models

## Commander: Tern speaking in station uniform

![Tern speaking with his arms folded in the station uniform, zero-based frame index 120 of the reviewed pilot](docs/commander-review/station/preview.png)

The reviewed station work pairs Tern's retained face, uniform and folded-arm pose with a speaking face patch in a fixed-camera 2.5D composite. The torso and arms remain still. The physical reaction to the news remains open for review.

**Watch:** [short wide pilot](docs/commander-review/station/pilot.mp4) · [matched close-up](docs/commander-review/station/close.mp4) · [full station dialogue reel](docs/commander-review/station/station.mp4) · [searchable local player](docs/commander-review/station/index.html)

**Review and reproduce:** [station cues, evidence and status](docs/commander-review/station.md) · [build both views or synthesize fresh dialogue with `--say`](docs/commander-build.md) · [asset and workflow map](docs/commander-map.md) · [illustrated Commander review and historical studies](docs/commander-review/README.md)

The two short views are a matched 182-frame, 24 fps, 1280 × 720 `GIVE_FUEL` pair. The portable build reproduces them byte-for-byte from the checked-in image, oral, timing and rendering inputs plus the original external Ogg. On Linux, `--say TEXT` uses stock Flite to synthesize new audio, timed phones and both views without the Ogg. The full reel contains 240 recordings and 88,355 frames; rebuilding it requires the workstation's external recordings and alignment pipeline.

## Syreen: Talana portrait study

[Review the two performances and comparisons](docs/syreen-review/README.md) · [open the local player](docs/syreen-review/index.html) · [render a frame](recipes/syreen/portrait/README.md) · [upstream authoring research](recipes/syreen/authoring/README.md)

This is an unapproved character study. The pose, face and hair still need visual review. The game assets under `characters/races/syreen` are unchanged.

## Models and sources

Open current glTF models under [characters/races](characters/races). Each character keeps the same `model.glb` path across revisions. Separate props have their own `props.glb`. Zoq, Fot and Pik each have a subdirectory. [Commander working scenes](characters/commander/source) include rig and hair experiments. They are work in progress and are distinct from the fixed-camera Tern station composite.

The [Commander human study](docs/commander-study.md) documents earlier transfer and motion experiments. The [source guide](docs/sources.md) explains external dependencies. Tools, [generation recipes](docs/recipes.md), production skills and [pinned dependency metadata](recipes/models.json) are included. Keep downloaded weights and software outside this checkout.

A full clone contains the meshes, selected editable scenes, source art and eligible race movies and Blender scenes as ordinary Git blobs. No LFS installation or AI weights are needed to open a GLB.

## Check a clone

From the repository root, with Git and Python 3.11 or newer:

```sh
python3 scripts/import_sources.py --verify
python3 scripts/record_revision.py --verify-history
python3 scripts/check_index.py --all
```

The history check needs a full clone. It verifies the recorded imported sources against Git history. `import_sources.py --verify` checks the current imported-file inventory and hashes offline.

## Edit a model or source scene

Keep one stable path for each asset. Replace its contents in place, then update its recorded revision:

```sh
python3 scripts/record_revision.py characters/races/urquan/model.glb
python3 scripts/import_sources.py --verify
git add -- characters/races/urquan/model.glb manifests/sources.json
git commit -m 'Refine the Ur-Quan mesh'
```

Use `git log --oneline -- <path>` to find revisions. Recover or inspect a prior binary with `git show COMMIT:<path>`, writing it to a fresh location so the current file remains untouched. For example:

```sh
mkdir -p tmp
git show COMMIT:characters/races/urquan/model.glb > tmp/urquan-model.glb
```

Use the same workflow for movie, Blender-scene and Commander development sources. For a Blender edit, save to a fresh temporary file, validate it, replace the stable repository path, then run `python3 scripts/record_revision.py <path>` and commit the file with its manifest update. Do not create numbered copies or a release bundle. Enable the pre-commit guard once per clone with `git config --local core.hooksPath .githooks`. It rejects LFS pointers, common checkpoint formats, numbered GLB, MP4 and Blender copies and blobs of 100 MiB or more.

The repository history preserves 73 distinct eligible media and Commander source files: 44 movies, 22 race `video.blend` scenes and seven Commander development sources. Current race movies and scenes use `characters/races/<race>/video.mp4` and `characters/races/<race>/video.blend`. The oversized 207 MiB Commander `video.blend` is kept outside this history. See [asset history](docs/artifacts.md) and the [external scene instructions](docs/external-scene.md) for Git recovery and optional local restoration.
