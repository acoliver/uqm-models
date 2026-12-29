# Commander asset map and current film

## Review this first

- [Rebuild the talking Commander](commander-build.md): render the 182-frame `GIVE_FUEL` wide shot and close-up, then verify both against the reviewed MP4s.
- **[Current film: Tern in the station uniform](commander-review/station/station.mp4)**, the 240-recording wide-shot reel with the painted belt and trousers. It is the current, tracked film from the latest Commander review update.
- [Open the searchable frame-stepping player](commander-review/station/index.html). It switches between the wide shot and close-up at the same frame and searches the complete station reel.
- [Review notes and status](commander-review/station.md), including two reaction cues and the limits of the current acting.
- [Commander review index](commander-review/README.md).

To open the player from a clone, run this from the repository root:

```sh
python3 -m http.server 8080 --bind 127.0.0.1 --directory docs/commander-review/station
```

Then open `http://127.0.0.1:8080/`. The player fetches the checked-in media files over HTTP. The direct MP4 link above can be opened or downloaded without using the player.

## What is current, and what is an older study

The current review is the **Tern fixed-camera station composite** in `docs/commander-review/station/`. It includes the folded-arm uniform, belt and trouser detail in the wide shot and 240 indexed recordings. `station.md` records the current review status: retain Tern's portrait and uniform from `93fbe5a`; facial patch only moves in the shot. It explicitly asks for a more physical reaction to the news, so this is a review candidate with open acting work, not an approved final performance.

Several similarly named files are different work:

| Path | What it is | How to treat it |
|---|---|---|
| [`docs/commander-review/station/station.mp4`](commander-review/station/station.mp4) | Current full station reel, with the selected Tern uniform shot among 240 recordings | Start here for the current review |
| [`docs/commander-review/station/pilot.mp4`](commander-review/station/pilot.mp4) | Short wide-shot selection | Alternate short cut; also selectable in the player |
| [`docs/commander-review/station/close.mp4`](commander-review/station/close.mp4) | Matched close-up selection | Alternate view; also selectable in the player |
| [`characters/commander/speech/Commander_Speaking.mp4`](../characters/commander/speech/Commander_Speaking.mp4) | Earlier 182-frame, 24 fps, 1280 × 720 speech-scene movie | Historical staged speech study, not the current station composite |
| [`characters/races/commander/video.mp4`](../characters/races/commander/video.mp4) | Older race-gallery Commander movie | Separate earlier race asset |
| [`characters/commander/reviews/`](../characters/commander/reviews/) | Earlier head, neck, integration and motion diagnostics | Supporting studies, not the current uniform film |

The read-only branch-1 file `tmp/3d/scratch/show/commander_new.mp4` has SHA-256 `5b9370d8201ae0eaf69c925d04b7511cd7786c8b79740c3c78f0c7b26403088d`. That exact hash is recorded in `manifests/media-history.json` for the older `characters/races/commander/video.mp4` revision from `commander_v3`. It is not the current station reel. The present tracked `characters/commander/speech/Commander_Speaking.mp4` is a different cut and hash. Do not treat a local file named `commander_new.mp4` as evidence that the current film is absent or newer.

## Repository flow

```text
Current review / direct movie ──> docs/commander-review/station/{station.mp4,pilot.mp4,close.mp4,index.html}
              │                                  ▲
              ├── review status / evidence ──────┘ station.md + chapters.json
              │
              ├── GIVE_FUEL: scripts/build_commander.py + recipes/commander/station/ + original voice
              ├── portrait lineage: tern.md, earlier Rowan and portrait reviews
              ├── painted uniform reference: characters/races/commander/{hero.png,sprite_4x.png}
              ├── fixed-camera uniform algorithm: tools/human_face/station_uniform.py
              └── earlier staged rig lineage: characters/commander/source/Commander_Speaking.blend
                   └── older speech clip: characters/commander/speech/Commander_Speaking.mp4
```

`characters/races/commander/hero.png` and `sprite_4x.png` are reference art. `tools/human_face/station_uniform.py` implements the RGB registration and garment composite used for the belt/trouser restoration. The [portable pilot recipe](../recipes/commander/station/) holds the two static Tern views, station background, oral geometry, timing cues and renderer. Supply the original `commander-001.ogg` and the [build environment](commander-build.md). The other 239 recordings and the full-reel alignment and assembly workflow remain external.

The old staged speech source is also separate. `characters/commander/source/Commander_Speaking.blend` is the editable staged Blender rig scene; its matching `characters/commander/speech/Commander_Speaking.mp4` is an encoded review movie. The retained procedure sources are in `recipes/commander/tailored_speech_01/` and `recipes/commander/voice/`. These are not the source package for the Tern 240-recording station reel.

## Reproduction and update boundaries

### What a fresh clone can do

- Play and inspect the current tracked film/player using the local HTTP command above.
- Verify imported source inventory and Git history from the repository root:

  ```sh
  python3 scripts/import_sources.py --verify
  python3 scripts/record_revision.py --verify-history
  python3 scripts/check_index.py --all
  ```

  `--verify-history` requires a full Git clone. These checks do not render media.
- Run the portable tests after dependencies are already available. Do not install packages or fetch weights as part of these checks.

### What rebuilding the current full reel needs

The [workstation replay](commander-review/station.md#workstation-replay) records how the external `facet/radio` workspace assembled the full reel. It needs the complete recording catalog, all Ogg files and their corrected alignments. The portable pilot uses its own single-line catalog and writes into a fresh directory, leaving the reviewed cuts unchanged.

For the separate older speech scene, `recipes/commander/tailored_speech_01/run.sh` is a Blender wrapper, not a complete builder: from any directory, supply `UQM_3D_ROOT` for an existing Blender/tool environment and invoke the script with a blend path followed by Blender options. It sets its own working directory, limits runtime/cache paths under that recipe directory, and executes Blender with factory startup, autoexec disabled and two threads. `build.py` needs external source modules `waist_tailor_01/waist.py`, `grip_refine_01/hand.py` and `grip_field.npz`, an input scene, Blender, and an explicitly new `.blend` output path. It refuses to overwrite an existing output. `docs/recipes.md` and `characters/commander/source/tailored_speech_01/NOTES.md` describe the procedure and audits, but needed historical sibling assets are absent. The game Ogg voice is external as documented in `docs/sources.md`. This workflow cannot generate the current Tern station reel.

## Checks and review claims

`station.md` records the selected reel hashes and workstation checks: `uniform/result.json` reports 88,355 decoded frames, timestamps within 1 ms, 240 source waveform correlations with minimum 0.99479 and zero measured offsets; `uniform/views.log` records 132 decoded frames and sampled face/uniform comparisons. Those audit files are not in this checkout. This page reports their documented findings and does not claim to have rerun those checks or rerendered the film.

The workstation replay reports an unchanged close-up and chapter table relative to the prior cut; `station.md` also records that the current film changes the wide lower uniform region. Older speech-scene notes describe an 182-frame clip at 24 fps and its audio/geometry checks, which apply to that other movie only. No review status here implies approval of the remaining acting or other untested poses.
