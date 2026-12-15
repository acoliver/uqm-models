# Local asset bundles

The `v0.1.0` bundle set contains three ZIP files: UQM speech videos (including historical and scratch clips), 23 race `video.blend` projects, and a deliberately selected set of Commander source projects. The manifest records every original source-relative path, byte size, SHA-256 digest, and archive member. Video paths with identical bytes are stored once in the ZIP and mapped back to every original path during restore.

The selected Commander source set is `arm_rest_sculpt_01/trials/t01` through `t04`, the main `Commander_Speaking.blend` from `arm_mass_contact_01` and `_02`, and the authored face/head assembly. Other scratch contents, helper scripts, raw renders, caches, and model weights are excluded. No individual asset may be 2 GiB or larger. ZIP files and `SHA256SUMS` use deterministic member order, timestamps, permissions, and compression settings.

## Build and verify locally

From the repository root, with source assets at `tmp/3d`:

```sh
python3 scripts/artifacts.py build
python3 scripts/artifacts.py verify
python3 -m pytest -q tests/test_artifacts.py
```

For a different source checkout, pass `--source-root /absolute/path/to/3d` to `build`. Build refreshes `manifests/artifacts.json` with measured source sizes and hashes and writes the archives plus `SHA256SUMS` under `dist/v0.1.0/`. It does not publish a release.

## Restore a clean clone

A fresh clone with no checked-out source assets can restore the locally supplied release files into `restored/`:

```sh
python3 scripts/artifacts.py verify --bundle dist/v0.1.0
python3 scripts/artifacts.py restore --bundle dist/v0.1.0
```

The result preserves the former `tmp/3d/` relative tree under `restored/`, for example `restored/tmp/3d/races/arilou/video.mp4`. Restore validates archive checksums and each member before writing, rejects unsafe names and symlinks, and refuses any existing target file. Remove or choose another empty destination before retrying; it never replaces existing files.

After the assets are uploaded to the GitHub Release matching the requested tag, a clean clone can download and restore them with GitHub CLI (`gh`) already installed and authenticated:

```sh
python3 scripts/artifacts.py restore --release v0.1.0
```

Downloads are from `acoliver/uqm-models`; `GH_PROMPT_DISABLED=1` prevents interactive credential prompts. Existing download files are not force-overwritten. Authentication is not needed for public releases, while private-release access requires prior `gh auth login`. This command requires network access. Build, verify, tests, and restore from a local bundle work offline.

The committed manifest records each release ZIP's SHA-256 digest. Verify and restore compare the downloaded ZIPs against those committed digests and also check the downloaded `SHA256SUMS` file, so replacing both a ZIP and its sums file does not change the trusted checksum. The manifest hashes are an integrity check, not a signed provenance statement; obtain the clone itself from a trusted source. Do not run restore on an untrusted bundle without reviewing its origin.
