# Tern: Commander station dialogue

[Wide shot](http://127.0.0.1:18742/commander-station-tern/index.html) · [Close-up](http://127.0.0.1:18742/commander-station-tern/index.html#close) · [Search 240 recordings](http://127.0.0.1:18742/commander-station-tern/index.html#station)

The two `GIVE_FUEL` views match the earlier mechanics clip: 182 frames at 24 fps, 1280 × 720. Pause on a closure, step a frame and switch views at the same time. The station tab loads the 144 MB reel once for seeking because the local server returns whole files even for range requests.

## How the recording drives the face

The study holds [Tern](tern.md) in the crossed-arm pose. A frontal skin warp moves the lips, cheeks, chin and eyelids. A depth buffer places the 3D teeth and tongue behind the lips. The lower teeth rotate together about a jaw hinge. This 2.5D setup covers the fixed camera; other angles and continuous tissue collision remain untested.

The catalog contains 48 Commander and 192 Starbase recordings. Two phrases share `starbase-030`. Each original 11,025 Hz Ogg plays once. Its final Vorbis granule gives the sample count. A slot takes `ceil(samples × 24 / 11025) + 8` frames. Round the **global** frame boundary to the nearest sample, with ties up. This keeps the eight-frame gaps from accumulating timing errors.

PocketSphinx aligned 237 of 240 recordings on the first pass. A second pass recovered `commander-015`, `commander-019` and `starbase-082`. The first reel still missed speech in 16 recordings where a game substitution split the subtitles. In `starbase-045` the phone track ended at 10.62 s while the voice continued to 56.89 s. `join.py` attaches matching continuations without crossing another Ogg and realigns those recordings. Search for “micro-meteorite” and “dramatically” to check the later parts of `starbase-045` and `starbase-053`.

The aligner uses approximate pronunciations and expands numbers and ship references. The player labels ship substitutions `[ship]`. The original voice stays unchanged apart from decoding, resampling and AAC encoding. [Speech controls](../../tools/human_face/speech.py) anticipate sounds by 25 ms (`126efc4`). For sustained sound outside aligned intervals, the station pass eases the jaw open using audio energy (`53de545`). This fallback can respond to noise. It supplies no tongue or lip-shape information.

## Checks on the selected cut

- `full/master.log`: 40,413 estimated phones. All 2,806 M, P and B targets reached zero aperture at the nearest anticipated frame. Each track ended at rest.
- `full/result.json`: 88,355 decoded frames (1:01:21.458), all timestamps within 1 ms. Across 240 source waveforms, the lowest correlation was 0.99657 and all measured offsets were zero samples. This checks audio placement; individual phone times remain estimates.
- Each chapter had measurable mouth motion. Mean absolute changes between frames were below 0.001 gray levels for the arms and sampled background. `full/views.log` compares 132 decoded face patches against the animation controls, including every repaired line. Maximum mean absolute error: 2.73 levels or less on a 0–255 scale.

## Workstation replay

Run from `scratch/human-lab/pose-system/repair/model-study/facet/radio` with the original checkout, Tern frames, oral meshes, local Ogg files and private Python 3.11 environment. Git holds the speech controls and tests. The workstation holds the drivers, aligned cues, FFmpeg 7.0.2, PocketSphinx 5.1.1, NumPy, SciPy, OpenCV and Numba. Use `full/review` for the selected files. `reel` and `delivery` contain earlier cuts.

```sh
set -e
. ./env
sha256sum -c full/workflow.sha256
NEW=full/replay-01
mkdir "$NEW"
"$P" -B -c 'import finish,sys; finish.verify(); finish.encode.main([sys.argv[1],"station"])' "$NEW"
"$P" -B full/check.py "$NEW" full/selected.json "$NEW/check.json"
"$P" -B encode.py "$NEW" pilot
```

## Reviewed video SHA-256
- `full/review/station.mp4`: `67e1a7d845efd260bfddc216150de805d1b5e6194e4f235e30088e7a5b888171`
- `full/review/close.mp4`: `7483ab1e286c0a348b4bb5c2a611d9e368f158ed518c84e34a633cd8a8813bc3`
- `full/review/pilot.mp4`: `c8f66ce28a9ff8ded64191b94c1d0589469fd6ab6784f50e9fb5ebd067ed1200`
