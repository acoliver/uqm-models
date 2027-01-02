# Reproduce a Talana study frame

[Review the recordings and visual limitations](../../../docs/syreen-review/README.md) · [Upstream authoring](../authoring/README.md)

The supported entry point renders a PNG from tracked, evaluated 3D inputs. The original authoring workspace, native model runtime and audio are unnecessary for a still. The result preserves the current study, including the visual problems identified during review.

## Run from the models checkout

Use a Python 3.11 environment with NumPy, SciPy, Pillow, Numba and OpenCV. The Linux verification environment used numpy 2.2.6, scipy 1.17.1, pillow 13.0.0, numba 0.68.1 and opencv-python-headless 5.0.0.93.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -B scripts/build_syreen.py --key 003 --frame 14 --output dist/talana-vowel.png
python -B scripts/build_syreen.py --key 040 --frame 29 --output dist/talana-turn.png
python -B scripts/build_syreen.py --key 040 --frame 29 --wide --output dist/talana-seated.png
```

Use a fresh path for each output. Portraits are 1200 × 1200. `--wide` selects the 1944 × 856 seated camera. Optional `--yaw` ranges from −89 to 89 degrees. Indices are zero-based: 003 spans 0–36, 040 spans 0–173, at 24 fps. Frame 040:0 begins during speech; use 003:0 for a resting comparison.

## Checks

```sh
UQM_RUN_RENDER_INTEGRATION=1 python -B -m unittest discover -s tests -p test_build_syreen.py
cd recipes/syreen/portrait
PYTHONPATH=.:../.. python -B -m unittest discover -s keelmove -p 'test_*.py'
```

The first command includes an actual frame render from a temporary working directory. The second covers the live geometry, gaze, groom, shading, fitted inset and support patches. `keelmove/gauge_ids.npz` contains vertex IDs from the authoring gauge. `expression-study/balance/results.json` under `keelmove` records the earlier neutral solve; live tests independently evaluate the posed meshes. These tests check mechanics. Visual review requires the source paintings and matched frames.

## Where the build starts

* `daybreakfit/curve/day-bed.npz` holds the seated model. `port/talana.npz` is the fitted head and `port/tide.png` the registered texture. `studio/still.py` supplies projection and shading. Opal builds the groom; `keelmove/groom.py` refines its paths.
* `keelmove/motion.npz` supplies the skeleton track. `keelmove/expression-study/delivery/{003,040}.npz` supply the two timed performances. `keelmove/portrait.py` combines the body, facial controls, iris reprojection and oral geometry. It uses the repository's Commander dental assets and shared daylight implementation.
* `keelmove/regalia/fitted.npz` is the retained garment. Do **not** run `regalia/fitted.py:build()` to reproduce it: the later candidate differs and that function replaces the saved mesh. The renderer only reads the retained file. `keelmove/inset/fitted.py` builds the console; its tests compare the result to `fitted.npz` in the same directory.
* `keelcam/camera.json`, `keelscene/back.png` and `keelroom/back.png` supply the wide view. The review movies are pre-encoded artifacts. Rebuilding the underlying poses, preparing fresh lines or encoding full original-voice performances requires the separate authoring environment, FFmpeg and external UQM recordings. The earlier real-time playback check reported shorter wall times than the encoded durations; timing conclusions refer to stream timestamps and decoded audio.
