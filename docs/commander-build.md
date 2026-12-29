# Rebuild Tern's speaking station views

[Short wide pilot](commander-review/station/pilot.mp4) · [matched close-up](commander-review/station/close.mp4) · [full station dialogue reel](commander-review/station/station.mp4) · [searchable local player](commander-review/station/index.html) · [asset map](commander-map.md) · [review status](commander-review/station.md)

[`build_commander.py`](../scripts/build_commander.py) renders the two Tern station views at 1280 × 720 and 24 fps. The reviewed `GIVE_FUEL` pair has 182 frames. `--voice` replays the original utterance using its recorded timing. `--say` synthesizes new dialogue, derives fresh phone timing from the same Flite utterance and pads each render through a short resting tail. Both paths animate a face patch over the fixed-camera images and composite the uniform. The body remains in its fixed folded-arm pose, so the recipe produces no full-body motion. It also does not regenerate the complete 240-recording station reel.

## Rebuild the reviewed `GIVE_FUEL` pair

Supply the original `commander-001.ogg` from UQM's 3DO voice data. The build requires Python with NumPy, OpenCV, Pillow, SciPy and Numba, plus FFmpeg with Vorbis decoding, libx264 and AAC. It uses no previous movies. For the production workstation with the sibling game checkout:

```sh
UQM=../branch-1
export COMMANDER_PYTHON="$UQM/tmp/3d/venv/bin/python"
export UQM_VOICE_FILE="$UQM/sc2/content/addons/3dovoice/commander/commander-001.ogg"
export FFMPEG="$UQM/tmp/uqm-models/scratch/human-lab/pose-system/repair/model-study/facet/radio/ffmpeg"
mkdir -p tmp
export TMPDIR="$PWD/tmp"
"$COMMANDER_PYTHON" -B scripts/build_commander.py \
  --voice "$UQM_VOICE_FILE" --ffmpeg "$FFMPEG" --output tmp/commander-demo
```

Elsewhere set those three variables to the local interpreter, voice file and FFmpeg executable. With `ffmpeg` on `PATH`, omit `--ffmpeg`. The executable above is the workstation's FFmpeg 7.0.2 binary. The build uses no Python code or artwork from that scratch directory.

Choose a fresh output directory inside the checkout for each run. Open `tmp/commander-demo/pilot.mp4` or `tmp/commander-demo/close.mp4` for playback. The adjacent JSON files record the source PCM digest, sample count, phrase, frame count and frame rate. To check those movies again without rendering:

```sh
python3 scripts/build_commander.py --verify --output tmp/commander-demo
```

## Synthesize new dialogue

On Linux, `--say` uses installed Flite shared libraries and the stock `cmu_us_rms` voice. It synthesizes the waveform and reads that utterance's timed `Segment` relation. It does not read the recorded pilot, catalog, existing phone cues or previous videos. Flite audio is resampled to 11,025 Hz for the station renderer while phone intervals remain on the original utterance clock. The output folder must be fresh and inside this checkout.

```sh
"$COMMANDER_PYTHON" -B scripts/build_commander.py \
  --say 'Sam I am.' --ffmpeg "$FFMPEG" --output tmp/commander-sam
```

This writes `wide.mp4`, `close.mp4`, `speech.wav`, `phones.json` and per-view JSON manifests. The manifests include dynamic frame count and duration. The 12-frame tail is half a second at 24 fps, allowing the mouth to return to rest after short dialogue. Supply other short English text with the same `--say TEXT` argument. This path needs no original Ogg recording.

## How the pictures are made

1. [`performance.py`](../recipes/commander/station/performance.py) combines the [folded pose](../recipes/commander/station/assets/pose.png) or [front portrait](../recipes/commander/station/assets/front.png) with the [window](../recipes/commander/station/assets/window.png). [`station_uniform.py`](../tools/human_face/station_uniform.py) registers the [painted belt and trousers](../characters/races/commander/hero.png) in the wide shot.
2. [`encode.py`](../recipes/commander/station/encode.py) decodes the Ogg to 11,025 Hz mono and uses the [catalog](../recipes/commander/station/assets/catalog.json) length of 80,992 samples. [`speech.py`](../tools/human_face/speech.py) uses the [timed phones](../recipes/commander/station/assets/commander-001.json) and recording energy. New dialogue instead gets phone timing from Flite.
3. [`dental.py`](../recipes/commander/station/dental.py) poses the jaw and tongue using [numeric mesh data](../recipes/commander/station/assets/oral.npz). The renderer warps the face and composites the mouth interior. FFmpeg combines the moving patch, static scene and audio.

## Verify reproducibility

A successful build matches both reviewed SHA-256 values in the [station review](commander-review/station.md#reviewed-video-sha-256). The recorded replay used Python 3.11, NumPy 2.2.6, OpenCV 5.0.0, Pillow 13.0.0, SciPy 1.17.1, Numba 0.68.1 and FFmpeg 7.0.2. Other encoder builds can change the bytes. A mismatch leaves the files available for inspection.

With the variables above set, run `python3 -m pytest -q tests/test_build_commander.py`. The integration test copies only required code and source assets to a fresh directory and rebuilds both movies with isolated Python imports. It skips rendering when the external voice or FFmpeg is unavailable.
