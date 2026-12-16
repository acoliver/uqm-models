# Imported character sources

`characters/races/` contains current race assets selected from the source workspace: 27 `model.glb` (including Ur-Quan and Talking Pet), 2 `props.glb`, 2 `human.blend`, race briefs, configuration/JSON, source sprites, concepts, turnarounds, and the canonical media files `video.mp4` and `video.blend` where supplied. The early `urquan` and `talkingpet` data are included. Review material and generated intermediate assets remain outside the canonical race directories. Across the repository history, 44 distinct movies, 22 race `video.blend` scenes and seven Commander development sources are preserved. The oversized 207 MiB Commander race scene is external and optional. Commander sources and authored references are kept under `characters/commander/` at stable repository paths. No work was promoted as an approved deliverable.

`manifests/sources.json` is the imported-file inventory. Every entry records the repository-relative destination (`path`), original repository-relative source (`source`), byte count, and SHA-256. Current binary assets keep stable paths, such as `characters/races/<race>/model.glb`, `video.mp4` and `video.blend`. Replace each file in place through Git so its history records revisions rather than encoding versions in filenames. The early Ur-Quan and Talking Pet models and their concept/turnaround references are included at stable paths.

Run from this repository with the sibling UQM checkout layout (`../3d`):

```sh
python3 scripts/import_sources.py
python3 scripts/import_sources.py --check
python3 scripts/import_sources.py --verify
```

Use `--core-root /path/to/uqm-checkout` when the core checkout is elsewhere; that root contains `tmp/3d`. `--check` compares the manifest and imported files with their originals and needs the original checkout. `--verify` is fully offline: it validates manifest structure and path safety, hashes and sizes every imported file, and rejects missing, extra, corrupt, unsafe, or symlinked assets. It works from a clean clone without access to any original checkout.

The importer uses the checked-in source manifest as its allowlist, rejects symlinks and Git LFS pointer files, verifies copied bytes and hashes, and will not replace different imported asset material. Use the original workspace only for initial migration checks. Later edits recorded in Git will differ from that workspace. To check a regular clone, run `python3 scripts/import_sources.py --verify` and `python3 scripts/record_revision.py --verify-history`; both checks are offline, and history verification requires the full Git history. Record edits to manifest-managed binaries with `python3 scripts/record_revision.py <path>` before committing the binary and its manifest update.

## External dependencies and restore notes

- The Commander speech and hair scenes contain packed image data. They also retain packed image source paths to the original scratch tree, including a `hero_face.png` locator. That source image is included at `characters/races/commander/fit/hero_face.png` (SHA-256 `a8d9757c0ac3d9de85d1f86f6c2f89d41a2c1c5a82c2f16b68e3343ed512092a`). When editing those files in a different checkout, repoint the image source to that imported reference if the packed image is unpacked or refreshed.
- The speech scene uses external, unpacked voice audio at the core game path `sc2/content/addons/3dovoice/commander/commander-001.ogg`; SHA-256 `094e7dbd7022a37c244ab9af856794d4be1ee86a11e650ecc357e3531193a95d`. Restore it from the matching UQM core data checkout at that path. It is deliberately not duplicated into this asset bundle.
- Hair collection `.blend` is a Blender library asset and may open with an empty scene by itself; append or link its datablocks from `Commander_Hair.blend`.
- Original Blender authoring tools, renderers, weights, and unrelated project data are not bundled. Restore those from the relevant project/tool checkout if further editing needs them.

Saved dependencies were inspected with the local Blender 4.5 background executable and `--disable-autoexec`; use `BLENDER_USER_RESOURCES=tmp/3d/blender_user`, `nice -n 10`, and `-t 2` for the same constrained inspection. The listed packed image content loaded; the voice file exists in the core checkout. The source locator for the packed face image does not resolve from the newly imported scene's location, which is why the standalone reference and restore instruction are included.
