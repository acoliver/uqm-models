# UQM character models

Open the current glTF models under [characters/races](characters/races). Each character keeps the same `model.glb` path across revisions. Separate props have their own `props.glb`. Zoq, Fot and Pik each have a subdirectory. [Commander working scenes](characters/commander/source) include separate rig and hair experiments. They are work in progress.

A full clone contains the meshes, selected editable scenes and source art as ordinary Git blobs. No LFS installation or AI weights are needed to open a GLB. The [source guide](docs/sources.md) explains how to reconnect external audio in Blender. Tools, [generation recipes](docs/recipes.md), production skills and [pinned dependency metadata](recipes/models.json) are included. Keep downloaded weights and software outside this checkout.

## Check a clone

From the repository root, with Git and Python 3.11 or newer:

```sh
python3 scripts/import_sources.py --verify
python3 scripts/record_revision.py --verify-history
python3 scripts/check_index.py --all
```

The history check needs a full clone. The first three commits reconstruct milestones from archived files. [The historical manifest](manifests/history.json) maps the original paths relative to `tmp/3d` to their commits and SHA-256 digests. The [current manifest](manifests/sources.json) records hashes and import provenance relative to the core checkout.

## Edit a model

Enable the checked-in pre-commit guard once per clone with `git config --local core.hooksPath .githooks`. It rejects LFS pointers, common checkpoint formats, numbered GLB copies and blobs of 100 MiB or more.

Replace the GLB in place. Record the new hash and commit the model with the manifest. For example:

```sh
python3 scripts/record_revision.py characters/races/urquan/model.glb
python3 scripts/import_sources.py --verify
git add -- characters/races/urquan/model.glb manifests/sources.json
git commit -m 'Refine the Ur-Quan mesh'
git log --oneline -- characters/races/urquan/model.glb
```

Use `git show COMMIT:characters/races/urquan/model.glb` redirected to a file outside the repository to inspect an older version. `--check` on the importer compares against the original migration workspace and is intended for validating the initial import only.

## Video and scene archives

The [artifact guide](docs/artifacts.md) covers the separate v0.1.0 bundles: 44 distinct videos, 23 render scenes and seven Commander development scenes. For a local bundle, run `python3 scripts/artifacts.py restore --bundle /path/to/dist/v0.1.0`. Restored files go under ignored `restored/`. Git alone does not contain these archives. Verify them against [the release manifest](manifests/artifacts.json) before relying on a backup.
