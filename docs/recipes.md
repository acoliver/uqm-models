# UQM character-modeling toolchain and recipes

This ordinary-Git tree stores first-party pipeline scripts, reusable production guidance and reproducibility instructions. Curated character GLBs and editable Blender sources live in Git. Model weights, render outputs, external audio, caches and upstream software stay outside Git. Do not run a fetch or generation command until the externally supplied dependencies and source assets are present.

## Layout and handoff

- `tools/`: curated first-party generation, projection, fitting, rigging, rendering, review and Commander animation scripts. The scripts live in this standalone tree; they do not require a `tmp/rd-uqm` checkout.
- `skills/`: the character-articulation, character-likeness/rendering and UQM project-adapter skills. General methods remain in the first two; trials, measurements and per-character state belong in work records.
- `recipes/models.json`: exact fetch manifest for the observed mini-Turbo, multi-view Turbo and Hunyuan3D-2 Turbo VAE snapshots.
- `recipes/commander/`: selected Commander human/voice procedures. Scene directories, intermediate files, cached hair strands, renders, videos and weights are not included.
- `characters/races/<race>/` contains race assets, including `hero.png` (for example `characters/races/commander/hero.png`). `characters/commander/source/` contains selected Commander trial sources. The rig recipes expect imported source files in these paths. Source scene geometry is never written by these recipes unless an explicit output path is passed.

The [Tern speaking station views](commander-build.md) use the portable `recipes/commander/station/` image, oral, timing and render inputs. That two-view build and Linux `--say TEXT` path are distinct from the staged Blender speech scene and complete workstation station-reel pipeline. See the [Commander asset map](commander-map.md) for the boundaries among those results.

There are prompt records for 21 of the 24 race concept directories. The other three concept records intentionally have empty `prompts` maps; their notes describe retained/reused imagery or human-model inputs. Do not infer missing prompt text from the images.

## Observed environment and external dependencies

Observed in the source workspace at migration time:

| Component | Observed version / identity |
|---|---|
| Python | 3.11.18 |
| PyTorch | 2.15.0+cpu |
| diffusers | 0.32.2 |
| transformers | 4.48.3 |
| huggingface-hub | 0.29.3 |
| NumPy | 2.2.6 |
| Pillow | 13.0.0 |
| rembg | 2.0.69 |
| trimesh | 5.2.0 |
| PyMeshLab | 2025.7.post1 |
| Blender | 4.5.15 LTS, Python 3.11.15 build |
| Hunyuan source | `Tencent-Hunyuan/Hunyuan3D-2`, Git commit `f8db63096c8282cb27354314d896feba5ba6ff8a`; one local modification described below |
| Hunyuan shape model used in `gen_shape.py` | `tencent/Hunyuan3D-2mini`, revision `f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6`, `hunyuan3d-dit-v2-mini-turbo` |
| Multi-view script's model ID | `tencent/Hunyuan3D-2mv`, revision `3a761b539b29fe4ff64714813aa9560fd66f5de0`, `hunyuan3d-dit-v2-mv-turbo` |
| Multi-view VAE model ID | `tencent/Hunyuan3D-2`, revision `9cd649ba6913f7a852e3286bad86bfa9a2d83dcf`, `hunyuan3d-vae-v2-0-turbo` |

These are observed versions, not a lockfile. The environment is machine-specific and no package installation is performed by this repository. Obtain dependencies separately in an isolated environment, then record the actual resolved wheel versions and platform. The Hunyuan source has `requirements.txt` with unpinned names and is not bundled here. Upstream repository URL: `git@github.com:Tencent-Hunyuan/Hunyuan3D-2.git`. Checkout the recorded commit rather than the moving default branch. The exact model repository ID is case-sensitive: `tencent/Hunyuan3D-2mini` (lowercase `tencent`, uppercase `H` and `D`). In this checkout, model files are expected beneath the external model root `tencent/Hunyuan3D-2mini` when using the upstream default cache layout, or at the directory named by `UQM_HY3D_MODEL_DIR`. Set up the Hunyuan source externally at its pinned commit, then expose its `hy3d/` directory to the same Python interpreter used by the recipe, for example with `PYTHONPATH=/path/to/Hunyuan3D-2/hy3d:${PYTHONPATH:-}`. Verify `python -c 'import hy3dgen'` with that interpreter before invoking generation. Do not copy upstream implementation into M.

Other external imports vary by entry point: PyTorch, Hunyuan3D `hy3dgen`, PIL, NumPy, trimesh, SciPy, xatlas, PyYAML, safetensors, OpenCV, Blender's Python modules, and Blender's `aud` module. The source environment also has `BLENDER_USER_RESOURCES` set to the existing Blender user directory for add-ons. Confirm imports for the actual entrypoint before running it. Do not install anything as part of this recipe migration.

### Pinned model files and fetch

`recipes/models.json` fixes each repository ID, commit revision, relative file name and file size. It records verified Hugging Face LFS SHA-256 values for large safetensors and Git blob SHA-1 IDs for small config files. The fetcher verifies the applicable digest and size before atomically installing each artifact. The multi-view shape checkpoint and its Hunyuan3D-2 VAE are separate repositories and both are recorded. The checkpoint files used here are the safetensors variants; duplicate `.ckpt` cache files are not needed by `gen_shape_mv.py`.

Fetch only when needed, directly into the Hugging Face cache outside this Git tree. The command creates snapshot contents and the `refs/main` files used by the upstream model lookup. Do not set the destination below `M`:

```sh
M="$PWD"  # run from the model repository root
CACHE="$HOME/.cache/uqm-models/hub"
MV_REV=3a761b539b29fe4ff64714813aa9560fd66f5de0
VAE_REV=9cd649ba6913f7a852e3286bad86bfa9a2d83dcf
MV_CACHE="$CACHE/models--tencent--Hunyuan3D-2mv"
VAE_CACHE="$CACHE/models--tencent--Hunyuan3D-2"
mkdir -p "$MV_CACHE/snapshots/$MV_REV" "$MV_CACHE/refs" \
         "$VAE_CACHE/snapshots/$VAE_REV" "$VAE_CACHE/refs"
python3 "$M/tools/fetch_pinned_weights.py" "$M/recipes/models.json" \
  "$MV_CACHE/snapshots/$MV_REV" --repo hunyuan3d-2mv-turbo
python3 "$M/tools/fetch_pinned_weights.py" "$M/recipes/models.json" \
  "$VAE_CACHE/snapshots/$VAE_REV" --repo hunyuan3d-2-vae-turbo
printf '%s' "$MV_REV" > "$MV_CACHE/refs/main"
printf '%s' "$VAE_REV" > "$VAE_CACHE/refs/main"
export HF_HUB_CACHE="$CACHE"
```

Repeat the same fetch invocation for `hunyuan3d-2mini-turbo` when reproducing the single-view path; its model files total about 4.23 GB. Multi-view shape weights total about 4.93 GB and the separate VAE about 407 MB. The tool downloads missing files and stops on a mismatched existing file. No credentials are embedded. For offline checks, run:

```sh
python3 -m unittest discover -s "$M/tools" -p 'test_fetch_pinned_weights.py' -v
```

The offline tests cover the pinned multi-view and VAE entries, SHA-256 and Git blob ID verification, size checks, matching existing files, mismatch cleanup and traversal rejection. They make no network request.

### Reproducing the local Hunyuan adjustment

The checked-out Hunyuan commit above has one local source change in the observed environment: in `hy3dgen/shapegen/models/autoencoders/surface_extractors.py`, inside `SurfaceExtractor.__call__`, pass `grid_logits[i].float()` to `self.run(...)` before extracting each mesh. That is the minimal edit required for this CPU/bfloat16 inference path, which otherwise passes bfloat16 logits into the surface extractor. Apply that change only in the external Hunyuan checkout after verifying the expected original line and diff; do not patch an upstream checkout automatically. The copied `tools/gen_shape.py` uses CPU float32 and the fixed seed; `gen_shape_mv.py` uses bfloat16 tensor loading and calls FlashVDM. The original source tree's uncommitted adjustment is a separate working-tree change and was not migrated as upstream code.

## Generation, projection and review flow

### Inputs and conditioning

Prepare a clean concept/reference image externally and keep its provenance with the character asset. `gen_shape.py` removes the background with Hunyuan's `BackgroundRemover`; it conditions on the supplied image, with no text prompt argument. The scripts do not retain the external concept-generation prompt or a prompt service/model identity. Store those with `characters/races/<race>/` if they become available. Do not claim reproducibility of concept creation from this repository alone.

### Image-to-shape baseline

With the external environment active, the upstream tree checked out at the documented commit, the source image in the character work directory and the pinned weight files at `MODEL_DIR`:

```sh
M="$PWD"  # run with the external Python environment active
PY=python3
export PYTHONPATH="${HY3D_ROOT:?set HY3D_ROOT to the upstream checkout}${PYTHONPATH:+:$PYTHONPATH}"
export HY3DGEN_MODELS="$HOME/.cache/uqm-models"
export UQM_HY3D_MODEL_DIR="$HY3DGEN_MODELS/tencent/Hunyuan3D-2mini"
"$PY" "$M/tools/fetch_pinned_weights.py" "$M/recipes/models.json" "$UQM_HY3D_MODEL_DIR" --repo hunyuan3d-2mini-turbo
INPUT="$M/characters/races/commander/hero.png"
mkdir -p "$M/scratch/commander"
OUT="$M/scratch/commander/shape_raw.glb"
"$PY" "$M/tools/gen_shape.py" "$INPUT" "$OUT" 5 256 turbo
```

The CLI defaults are 5 inference steps, octree resolution 256, variant `turbo`, `num_chunks=8000`, PyTorch CPU, 12 threads and generator seed `12345`. `batch_models.py` uses octree 320 unless a local `race.json` overrides it; do not conflate its default with the standalone script. `FaceReducer` caps output at 200,000 faces after floater and degenerate-face cleanup. The script writes an `_input_rgba.png` beside the mesh. For generated inputs and outputs, work only below the character's scratch/work directory and preserve the clean source.

The `gen_shape_mv.py` defaults are 5 steps, octree 256, 8,000 chunks, seed `12345`, CPU bfloat16, FlashVDM and multi-view inputs named `front.png`, `left.png`, `back.png`, `right.png` (any subset). It uses the pinned `tencent/Hunyuan3D-2mv` revision and checkpoint from `recipes/models.json`; the matching Turbo VAE snapshot is pinned separately as `tencent/Hunyuan3D-2`. Fetch both into the external Hugging Face cache as shown above, then set `HF_HUB_CACHE` to that cache when running the script. The cache refs and symlinks observed in the source workspace matched these snapshot revisions and blob hashes. `batch_models.py` orchestrates this multi-view path and must not be used as a one-command setup.

### Texture and asset QA

For one input view, `project_texture.py <mesh.glb> <input_rgba.png> <out.glb>` front-projects the painting onto the generated geometry; this preserves the original first-party single-view tool from `tmp/3d/project_texture.py`. For matched multi-view RGBA inputs, `project_texture_mv.py <mesh.glb> <rgba_prefix> <out.glb> [tex_res]` unwraps with xatlas, projects visible color from orthographic views, fills/pads UV charts and derives detail normal and roughness maps. Default texture size is 2048. Run `render_views.py` against the untextured and textured mesh with consistent cameras. Inspect whole-model front, quarter, profile and back images and the actual exported GLB in a clean scene before rigging. `remaster_roughness.py` and `slim_glb.py` are optional follow-on utilities; inspect each CLI before use. Do not promote model output based only on a successful command or numerical score.

### Human anatomy and articulation

Read `skills/character-articulation/SKILL.md` before fitting a body/rig, and `skills/character-likeness-and-rendering/SKILL.md` before face, texture, mouth or staged-render work. Use `build_human.py`, `pose_rig.py`, `pose_check.py`, `wrap_body.py` and related fitting tools as their CLI documents. Keep a neutral unposed baseline, separate shape from binding and pose, preserve source files and inspect clay in front/profile/quarter views. The wrapped-body regression test is self-contained and does not use model weights. Run it inside Blender, which supplies `bpy`; set the external tool root and direct test outputs into a disposable directory beneath `M/tools/`:

```sh
export UQM_3D_ROOT="$R/tmp/3d"
"$UQM_3D_ROOT/blender/blender" -b --python-exit-code 1 \
  -P "$M/tools/test_wrap_body.py" -- \
  --human "$UQM_3D_ROOT/scratch/cmd_v13t/human.blend" \
  --out "$M/tools/.wrap_body_test"
```
Remove `.wrap_body_test` after the run. The migrated test honors `UQM_3D_ROOT`; it never writes to the original human blend.

### Selected Commander human-rig recipes

The selected retained trials are **procedure sources**, not approved universal parameters. Their original input assets and generated results are intentionally not included. Source directory expected after the separate asset import is `M/characters/commander/source/` mirroring the P paths for these scenes.

- `recipes/commander/arm_rest_sculpt_01/scripts/sculpt_field.py` builds a rest-pose arm displacement field from an externally preserved `tailored_data.npz` and writes an explicitly named output `.npy`. Its recorded trial amplitudes are in millimetres, and the geometry/bone coordinates are Commander-specific. Do not apply them to another mesh. Example: `python3 .../sculpt_field.py /path/to/tailored_data.npz /path/to/arm_delta.npy '{}'`. The original `run.sh` is adapted to require `UQM_3D_ROOT`; it accepts a Blender file followed by Blender arguments.
- `recipes/commander/tailored_speech_01/build.py` layers waist and hand corrections from external Commander procedure sources into an editable staged speech scene, then saves a new blend and renders a still. The separate staged scene uses the stable path `characters/commander/source/Commander_Speaking.blend`; its history runs from the tailored base through `arm_mass`, trials `t01` to `t04`, and `t06`. The previous tailored scene remains available with `git show 26b5ed6:characters/commander/source/tailored_speech_01/Commander_Speaking.blend`. The required `waist_tailor_01/waist.py`, `grip_refine_01/hand.py` and `grip_field.npz` are not included in M; obtain matching external source directories and data, preserving those names beneath `characters/commander/source/` (or set `UQM_SOURCE_ROOT` to that source root). The build asserts frames 1-182 at 24 fps and refuses to overwrite an existing output blend. Use an explicit output path. `final_audio.py` compares external `UQM_VOICE_FILE` with `Commander_Speaking.mp4` beside `final_audio.py`; that separate movie is a review clip and is not matched to the `t06` scene. Provide the intended audio and review clip before running the check.
- `recipes/commander/hair_01/` preserves the Commander hair strand generator, attachment helpers and append scripts. The hair generator's observed parameters are seed 7, 1,500 guides, 46,000 child strands and 10 points per strand. It binds rigidly to the Commander head bone and expects a particular head mesh, rig, material and 23,087-vertex scalp mask. `APPEND.md` documents the constraints; the copied `test_append.sh` uses `UQM_3D_ROOT` and `UQM_SOURCE_ROOT`, and expects an external `Commander_Hair.blend` library. This geometry and seed are character-specific.

The copied scripts use `UQM_3D_ROOT`, `UQM_SOURCE_ROOT` or `UQM_VOICE_FILE` for external locations. Historical `line.json` and `video.json` files are retained byte-for-byte and can contain absolute paths from their source environment. `tools/batch_videos.py` rebases their `/races/<race>/...` paths beneath the supplied work root for runtime use; it reads line metadata without rewriting the historical JSON and writes a temporary `video.runtime.json` only while building the blend. The scene's original bone names and data schema remain domain-specific; the scripts do not retarget themselves to arbitrary rigs.

### Voice procedure

`recipes/commander/voice/speech_tracks.py` reproduces the retained track-building procedure from `tools/comm_video.py` for the given external audio file. Observed parameters: 24 fps; seed 7; jaw gain 0.3 (the source historical invocation's jaw override is not recorded); voice file was `commander-001.ogg`; 182 frames were used for the staged 7.58-second sequence. Set `UQM_VOICE_FILE` and provide Blender's `aud` module. The track procedure uses envelope, spectral centroid, sibilance, closure, seven viseme curves, asymmetric follow smoothing and a randomized blink track (`seed * 100`). It emits JSON weights and a summary. `compose_video.py` consumes numbered PNG frames and the same audio; its fixed output settings are 24 fps, H.264/AAC, 160 kbit/s audio and 48 kHz stereo. The original Commander voice recording is not copied into this Git tree.

Example invocation from a disposable character work directory, using Blender's bundled Python:

```sh
export UQM_VOICE_FILE=/path/to/externally-provided/commander-001.ogg
BLENDER="$R/tmp/3d/blender/blender"
"$BLENDER" -b --python-exit-code 2 --python "$M/recipes/commander/voice/speech_tracks.py" -- "$PWD"
```

Review quiet, loud and closing-mouth frames, decode the resulting movie, and compare its audio to the source waveform. The retained procedure documented that an absent historical jaw multiplier was replaced with 0.3; bitwise/historical movie parity is not established.

### Reusing the Zoq-Fot-Pik combo scene

The Zoq-Fot-Pik `line.json` describes a combined line from two game voice assets: `combo.ogg`, `combo.txt` and `combo.ts` must be supplied externally in the `zoqfotpik` work directory. The audio combines `SCOUT_HELLO1` spoken by Zoq from 0 to 12.44 seconds, a 0.5-second pause, then `SCOUT_HELLO2` spoken by Pik from 12.94 to 16.33 seconds. Its six subtitle lines are recorded in `characters/races/zoqfotpik/line.json`; that record also identifies key `COMBO` and includes the coordinate-system exchange. The scene uses separate Zoq, Fot and Pik models and animations, with Zoq and Pik speaker windows matching the two audio segments. `tools/batch_videos.py <work_root> zoqfotpik` rebases archived absolute media/model paths under `<work_root>` while leaving imported `line.json` and `video.json` unchanged. Ensure all three media files and the three models/animation files exist in the supplied work tree before running the queue.

### Gallery output

`tools/build_gallery.py` writes generated character files only beneath an explicitly supplied external directory. Example: `python3 "$M/tools/build_gallery.py" "$R/tmp/3d/races" --gallery-dir "$R/tmp/uqm-gallery"`. The tool rejects a destination inside M; it never writes to `M/characters/`.

## Provenance and known gaps

- Hunyuan model references are commit-pinned in the fetch manifest. LFS SHA-256 values and Git blob IDs were verified against the cached snapshots' symlink targets and blob contents; the large model files were already cached outside this repository.
- Config files use Git blob SHA-1 values because that is the available cache metadata. The fetcher computes Git's blob object hash and checks it along with file size.
- The exact environment versions above were observed, but there is no full dependency lock, wheel hash set, CUDA stack or platform-neutral environment export in this migration. The observed PyTorch build is CPU-only.
- The external image-concept prompt and service, and prompt-generation model revision are not present in the sources inspected.
- `batch_models.py` remains an older orchestration script: assumes a particular current-working-directory layout for `models/`, `hf/`, `u2net/`, `venv/` and `blender/`, writes `FAILED` markers and polls for views. It is retained as first-party source, but the direct commands above are preferred in this standalone tree until it is adapted and tested against this exact layout.
- Upstream code is not vendored. Acquire the Hunyuan checkout externally at the pinned source commit, apply the one documented local float cast, install dependencies only in a separately managed environment, then point the scripts to that checkout using their documented environment variables.
- The selected Commander procedure scripts depend on mirrored source data that is imported separately. Missing mirrored sibling scenes, source meshes, `tailored_data.npz`, speech blends, audio, or hair library must be reported as missing inputs, not fabricated from this repository.
