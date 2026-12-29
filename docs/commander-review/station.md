# Tern: Commander station dialogue

![Tern speaking with folded arms in station uniform, zero-based frame index 120 of the reviewed pilot](station/preview.png)

[Short wide pilot](station/pilot.mp4) · [matched close-up](station/close.mp4) · **[full station dialogue reel](station/station.mp4)** · [searchable synchronized player](station/index.html) · [asset map](../commander-map.md) · [portable build](../commander-build.md)

The short `GIVE_FUEL` views are a matched 182-frame pair at 24 fps and 1280 × 720. Tern retains the reviewed face, uniform and folded-arm pose. A 2.5D face patch moves for speech while the head, torso and arms stay fixed. The physical reaction to the news remains open for review. The folded-arm body stays fixed throughout.

The complete reel covers 240 recordings and 88,355 frames. Pause on a closure, step a frame and switch the short views at the same frame. The station tab loads the 63.3 MB reel once for seeking because the local server returns whole files even for range requests.

The [review directory](station/) includes the three selected MP4s, chapter data and player. After cloning, run `python3 -m http.server 8080 --bind 127.0.0.1 --directory docs/commander-review/station` from the repository root and visit `http://127.0.0.1:8080/`. The player fetches local media over HTTP. The raw game recordings and intermediate renders remain outside Git.

## Review status and cues

**Retain the [Tern portrait](tern.md), uniform and folded-arm pose from `93fbe5a`.** Only the facial patch moves in the speaking views. The head and body stay fixed, and the Commander delivers “WHAT?” with a deadpan expression. The physical reaction to the news remains an open review cue; this page does not claim hero approval.

In the full-reel [chapter list](station/chapters.json), compare `commander-005` at 00:48.042 (another lost lander) and `commander-018` at 03:18.417 (missing energy cores). Both open with an exclamation. The audio checks below measure synchronization; judge the reaction by watching the reel.

## Uniform in the wide shot

The [original sprite](../../characters/races/commander/sprite_4x.png) shows a dark belt with wide loops below the crossed arms. The [painting](../../characters/races/commander/hero.png) gives the buckle its rectangular outline and shows the trouser pockets. The first station crop ended above the waistband. The [station fit](../../tools/human_face/station_uniform.py) registers the painted hem, belt and trousers to the torso and softens the red reflection from the planet. This is a fixed-camera costume layer. The first 605 rows of the wide base are unchanged, and the close-up MP4 and chapter table match the prior cut byte for byte.

## How the recording drives the face

The study holds [Tern](tern.md) in the crossed-arm pose. A frontal skin warp moves the lips, cheeks, chin and eyelids. A depth buffer places the 3D teeth and tongue behind the lips. The lower teeth rotate together about a jaw hinge. This 2.5D setup covers the fixed camera; other angles and continuous tissue collision remain untested.

The catalog contains 48 Commander and 192 Starbase recordings. Two phrases share `starbase-030`. Each original 11,025 Hz Ogg plays once. Its final Vorbis granule gives the sample count. A slot takes `ceil(samples × 24 / 11025) + 8` frames. Round the **global** frame boundary to the nearest sample, with ties up. This keeps the eight-frame gaps from accumulating timing errors.

PocketSphinx aligned 237 of 240 recordings on the first pass. A second pass recovered `commander-015`, `commander-019` and `starbase-082`. The first reel still missed speech in 16 recordings where a game substitution split the subtitles. In `starbase-045` the phone track ended at 10.62 s while the voice continued to 56.89 s. `join.py` attaches matching continuations without crossing another Ogg and realigns those recordings. Search for “micro-meteorite” and “dramatically” to check the later parts of `starbase-045` and `starbase-053`.

The aligner uses approximate pronunciations and expands numbers and ship references. The player labels ship substitutions `[ship]`. The original voice stays unchanged apart from decoding, resampling and AAC encoding. [Speech controls](../../tools/human_face/speech.py) anticipate sounds by 25 ms (`126efc4`). For sustained sound outside aligned intervals, the station pass eases the jaw open using audio energy (`53de545`). This fallback can respond to noise. It supplies no tongue or lip-shape information.

## Checks on the selected cut

- `uniform/station.log`: 40,413 estimated phones. All 2,806 M, P and B targets reached zero aperture at the nearest anticipated frame. Each track ended at rest.
- `uniform/result.json`: 88,355 decoded frames (1:01:21.458), all timestamps within 1 ms. Across 240 source waveforms, the lowest correlation was 0.99479 and all measured offsets were zero samples. This checks audio placement; individual phone times remain estimates.
- Each chapter had measurable mouth motion. Mean absolute changes between frames were below 0.001 gray levels for the arms and sampled background. `uniform/views.log` checks 132 decoded frames, including every repaired line. Maximum mean absolute errors on a 0–255 scale were 2.97 for the face and 2.02 for the uniform.

## Reproduce the short views

[Rebuild Tern's two speaking views](../commander-build.md) from the portable recipe and verify them against the reviewed MP4s. Its `--say TEXT` option synthesizes fresh dialogue and phone timing on a dynamic timeline. The recipe covers these short views only. The workstation procedure below describes the separate full-reel pipeline.

## Workstation replay

Run from `scratch/human-lab/pose-system/repair/model-study/facet/radio` with the original checkout, Tern frames, oral meshes, local Ogg files and private Python 3.11 environment. Git holds the speech controls and tests. The workstation holds the full-reel drivers and aligned cues, FFmpeg 7.0.2, PocketSphinx 5.1.1, NumPy, SciPy, OpenCV and Numba. The station reel uses H.264 CRF 19 with a maximum keyframe interval of 960 frames and 80 kb/s mono AAC. The short views retain the previous settings.

The workstation keeps the original inputs and a second manifest for the uniform. Rebuild the wardrobe from the frozen base, compare it to the reviewed version and render into a fresh directory:

```sh
set -e
. ./env
export PYTHONPATH="$PWD:$PYTHONPATH"
sha256sum -c full/workflow.sha256
sha256sum -c uniform/workflow.sha256
NEW=uniform/replay-01
mkdir "$NEW"
"$P" -B uniform/fit.py replay-01/base
cmp "$NEW/base.png" uniform/after.png
"$P" -B uniform/build.py "$NEW" pilot
"$P" -B check_short.py "$NEW" pilot
"$P" -B uniform/build.py "$NEW" station
"$P" -B full/check.py "$NEW" full/selected.json "$NEW/check.json"
```

## Reviewed video SHA-256
- [close.mp4](station/close.mp4): `7483ab1e286c0a348b4bb5c2a611d9e368f158ed518c84e34a633cd8a8813bc3`
- [pilot.mp4](station/pilot.mp4): `ec7f4cac69cb59353ef3b000c9dfaa636ceb58339a4c3650c8a06505a5f50e88`
- [station.mp4](station/station.mp4): `3bd025ff594d80d51fd7d152c944a3c35780e95d380df49a92685bf4f93a6a6a`
