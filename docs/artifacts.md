# Media and source history

Media and editable source assets are versioned in Git under stable paths. There is no ZIP build, release upload, download or restore workflow for a normal checkout. The history contains 73 distinct eligible assets: 44 movies, 22 race `video.blend` scenes and seven Commander development sources. Duplicate source files are retained once at their canonical paths. The 207 MiB Commander race `video.blend` is excluded from the eligible set and remains an optional external source.

Current race assets live at `characters/races/<race>/video.mp4` and `characters/races/<race>/video.blend`. Each binary keeps one stable name at that path; revisions are commits rather than suffixes or separately versioned exports.

## Inspect or recover a revision

From the repository root, find revisions for a file and inspect its commit history:

```sh
git log --oneline -- characters/races/syreen/video.mp4
git log --oneline -- characters/races/syreen/video.blend
git show COMMIT:characters/races/syreen/video.mp4 > /tmp/syreen-video.mp4
```

Choose a new output location when recovering a binary. Do not redirect `git show` over the current tracked file. Blender scene changes should be made in a temporary working copy, validated, and then saved over the single canonical name. Record the change with:

```sh
python3 scripts/record_revision.py characters/races/syreen/video.blend
python3 scripts/import_sources.py --verify
python3 scripts/record_revision.py --verify-history
```

Commit the changed binary and any matching manifest changes together. The verification commands are offline. A full Git clone is needed for history verification.

## Commander source lineage

For the current [Tern uniform reel and searchable player](commander-review/station.md), see the Commander review. The earlier speech clip and Blender scene below have separate histories.

The current working Commander speech scene is `characters/commander/source/Commander_Speaking.blend`. Its recorded progression runs from the tailored base through `arm_mass`, trials `t01` to `t04`, and the latest `t06` scene. The earlier tailored scene remains recoverable from `26b5ed6:characters/commander/source/tailored_speech_01/Commander_Speaking.blend`:

```sh
git show 26b5ed6:characters/commander/source/tailored_speech_01/Commander_Speaking.blend \
  > /tmp/Commander_Speaking-tailored.blend
```

The separate `characters/commander/speech/Commander_Speaking.mp4` is a review clip. It is not a render matched to the `t06` scene. Other distinct head and rig studies are kept under `reviews/` and can be inspected with `git log -- <path>` and recovered with `git show COMMIT:<path>`.

## Optional oversized external scene

The 207 MiB Commander race `video.blend` is the sole optional large external scene. See [external scene](external-scene.md) for safe copy instructions. Ordinary clones need no external archive, release package, ZIP utility or publication step. Old `dist/v0.1.0` backups and `manifests/artifacts.json` provenance may be retained where available, but current work does not depend on them.
