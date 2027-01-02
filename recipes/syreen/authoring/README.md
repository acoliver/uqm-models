# Syreen / Talana authoring source archive

This directory preserves selected upstream authoring material for Talana's native pose, fitted head, facial timing, garment and hair studies. It is a source archive for study and provenance. The active renderer and portrait recipe remain in the sibling `../portrait/` directory; this archive does not replace or duplicate that recipe.

## Source and selection

The original authoring workspace is `../../../scratch/syreen-lagoon/reef/` relative to this file's parent. Files were selected from the named studies while retaining their original subdirectory names. The archive includes the native pose and fitting inputs, solver and validation code, control curves, selected facial-performance code and tests, garment/hair design studies, camera data, and small speech-reference files. It intentionally excludes scratch runs, logs, caches, images of rendered output, large motion/performance exports, and model weights.

Several requested paths already belong to the active portrait recipe and are therefore referenced there rather than copied here: `keelmove/fixation.py`, `port/fit.py`, `port/render.py`, `opal/binding/hem.py`, `opal/dress/suit.py`, `opal/cascade/hair.py`, `opal/groom/groom.py`, and `opal/groom/build.py`. The authored landmark correspondences are retained here as `port/landmarks.csv`. The evaluated head archive is owned by the active recipe at `../portrait/port/talana.npz`, and its fitting implementation remains under `../portrait/port/fit.py`.

The speech references retained here are `keelvoice/recognition.txt`, `keelvoice/README.txt`, and `keelvoice/motion.json`. These are source cues/study notes, not a bundled delivery or an independently reproducible performance. `tidalvoice/script.py` and its source tests are preserved; generated face/motion archives and large recordings are not.

## Dependency boundary

The files retain their upstream relative imports and source conventions. Some need neighboring studies from the original reef workspace, including `lantern`, `inlet`, `sound`, `limb`, and additional `keelmove` inputs. Native MHR operations also require the external `human-lab/commander-mhr/runtime` code and model assets; body construction references those assets. The original port documentation refers to the `3d/venv` Python environment. Python dependencies used across these studies include NumPy, SciPy, PyTorch, Pillow, OpenCV, and Numba, with media checks additionally relying on tools such as ffmpeg.

The original studies were developed with these workspace-relative dependencies and, in some cases, manually prepared external assets. In the archived copies of `tidalvoice/script.py` and `keelcam/fit_camera.py`, machine-specific absolute file references are replaced by `tidalvoice/source/` and `keelcam/sprite_4x.png`, respectively; provide those external inputs there if rerunning those studies. This archive does not vendor model weights or claim that native reconstruction is standalone. Restore the remaining documented sibling inputs and runtime dependencies from the authoring environment and follow each study's own instructions. Do not treat this study archive as the active portrait build recipe.

## Research versus runtime

The original study notes and tests describe their original working directories. Use [the frame recipe](../portrait/README.md) for the portable check. The current camera is in `../portrait/keelcam/`. `keelvoice` records the first 040 cue study; its historical WAV is external. The original UQM voice files are `sc2/content/addons/3dovoice/syreen/syreen-{003,040}.ogg` in the game checkout. The archived MP4s contain the performances. The calibrated delivery arrays supersede the earlier cue experiments.

`keelmove/coiffure.py` and the earlier Opal renderer variants document experiments. They are outside the renderer and its test suite. The rejected coiffure failed face coverage, initial displacement and temple width checks. The later garment generator misses the 0.08 radian bend limit, while the retained mesh has shoulder gaps. Keep these separate from the live renderer when deriving new designs.
