Talana syreen-040 voice preparation
====================================

Source: ../../../../../../sc2/content/addons/3dovoice/syreen/syreen-040.ogg
The WAV is a direct FFmpeg decode to mono, 11,025 Hz, signed 16-bit PCM. No
filter, time stretch, synthesis, or other performance edit is applied.

Files
-----
speech.wav       Lossless PCM decode of the source Ogg/Vorbis stream.
recognition.txt  Output from the already-cached local Whisper tiny.en model.
morning.vtt      Four phrase captions. Boundaries follow waveform activity and
                 manual phrase segmentation; they are estimates, not forced alignment.
motion.json      24 fps face-control track, word intervals and expressive beats.
prepare.py/.sh   Reproducible local decode, Whisper text verification and export.
test_artifacts.py Output contract tests.

Motion schema version 1
-----------------------
`fps` is 24; frames are indexed from zero, with `time` in seconds. Each frame
has `word` (active recognized word or null) and `mouth` with normalized
0..1 controls: `aperture`, `rounding`, `spread`, and `smile`. `words` contains
text and approximate start/end seconds. `expressive_beats` gives time, kind,
and a short acting note. The viseme values are broad estimates derived from
word spellings and intervals. The audio does not encode recoverable facial
motion, and this track is not phoneme-level lip synchronization.

Reproduce from this directory with `./prepare.sh`. The script uses only the
local FFmpeg executable and cached Whisper setup already present under the
reef workspace. It uses a workspace-local TMPDIR and does not fetch resources.
