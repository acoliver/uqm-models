# Commander speaking-shot assets and workflows

## Start with Tern in the station uniform

![Tern speaking with folded arms in the station uniform, zero-based frame index 120 of the reviewed pilot](commander-review/station/preview.png)

Tern retains the reviewed face, uniform and folded-arm pose. A fixed-camera 2.5D face patch supplies speech animation; the head, torso and arms remain still. The physical reaction to the news is an open review cue.

- [Short wide pilot](commander-review/station/pilot.mp4) · [matched close-up](commander-review/station/close.mp4): the 182-frame, 24 fps, 1280 × 720 `GIVE_FUEL` pair.
- [Full station dialogue reel](commander-review/station/station.mp4): 240 recordings and 88,355 frames, about 61 minutes.
- [Searchable synchronized player](commander-review/station/index.html): search recordings and switch between wide and close views at the same frame. A local HTTP server is needed to use its media search and controls.
- [Review status and cues](commander-review/station.md): acting notes, synchronization findings and limits.
- [Build both short views and verify them](commander-build.md), or use Linux [Flite `--say TEXT`](commander-build.md#synthesize-new-dialogue) to synthesize fresh speech, phone timing and wide/close views.

## What the portable build reproduces

The tracked recipe combines the static Tern views and station background with oral mesh data, timed phones and renderer code. It accepts the original external `commander-001.ogg` for the reviewed `GIVE_FUEL` utterance. Portable replay of both short views was verified byte-for-byte against the tracked MP4s. The `--say TEXT` path uses installed Linux Flite libraries to synthesize a new waveform and timed phone segments, then renders both views at a dynamic duration with a short resting tail. It does not need the Ogg.

Neither path rebuilds the full 240-recording reel. The complete reel depends on all original recordings, aligned cues and workstation assembly sources outside this checkout. The arm pose remains fixed in the portable recipe; it does not model arm motion.

## Asset relationships

| Asset | Role |
|---|---|
| [`docs/commander-review/station/preview.png`](commander-review/station/preview.png) | Static zero-based frame index 120 from the reviewed short wide pilot, embedded above |
| [`docs/commander-review/station/pilot.mp4`](commander-review/station/pilot.mp4) | Short wide `GIVE_FUEL` view |
| [`docs/commander-review/station/close.mp4`](commander-review/station/close.mp4) | Matched short close-up |
| [`docs/commander-review/station/station.mp4`](commander-review/station/station.mp4) | Complete station dialogue reel |
| [`docs/commander-review/station/index.html`](commander-review/station/index.html) | Searchable local player for the complete reel and synchronized short views |
| [`recipes/commander/station/`](../recipes/commander/station/) | Portable images, oral data, timing inputs and render recipe for the short views |
| [`characters/races/commander/hero.png`](../characters/races/commander/hero.png) and [`sprite_4x.png`](../characters/races/commander/sprite_4x.png) | Painted portrait and sprite references for the uniform |
| [`tools/human_face/station_uniform.py`](../tools/human_face/station_uniform.py) | Wide-view registration and garment composite |
| [`characters/commander/source/Commander_Speaking.blend`](../characters/commander/source/Commander_Speaking.blend) | Separate staged Blender rig scene, not the source of the Tern station composite |
| [`characters/commander/speech/Commander_Speaking.mp4`](../characters/commander/speech/Commander_Speaking.mp4) | Separate earlier staged speech review movie |
| [`characters/races/commander/video.mp4`](../characters/races/commander/video.mp4) | Race-gallery Commander movie, a separate asset |

The race-gallery movie, staged Blender scene and Tern station composite are distinct results. Portrait history and earlier motion investigations are linked from the [Commander review](commander-review/README.md) and [human study](commander-study.md).

## Open the searchable player locally

From the repository root, serve the player directory:

```sh
python3 -m http.server 8080 --bind 127.0.0.1 --directory docs/commander-review/station
```

Then open `http://127.0.0.1:8080/`. This local address is an instruction for the reader's own clone; the GitHub pages above link directly to tracked MP4s and remain useful without a local server.

## Reproduction boundaries

- [Portable two-view build](commander-build.md) rebuilds and verifies the wide/close `GIVE_FUEL` pair. It does not rebuild the full reel.
- [Station review](commander-review/station.md#workstation-replay) records the workstation full-reel pipeline and its external dependencies. Those historical audit files and the source workspace are not included here.
- [Earlier portrait and rig studies](commander-review/README.md#historical-fold-motion-and-mouth-experiments) describe separate geometry and animation experiments. Their rejection findings apply to those tested paths, not to the fixed-camera Tern speaking shot.
