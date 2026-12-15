"""Assemble rendered frames + voice + game subtitles into an MP4 (Blender VSE).

blender -b -P demo/compose_video.py -- <frames_dir> <voice.ogg> <dialogue.txt> <timing.ts> <KEY> <out.mp4>

Subtitle pages come straight from the game data: <dialogue.txt> holds the
text under "#(KEY)", one page per line, and <timing.ts> lists the page
durations in milliseconds (the last page runs to the end of the clip), which
is how UQM itself pages comm text.
"""
import os
import sys

import aud
import bpy

argv = sys.argv[sys.argv.index("--") + 1 :]
frames_dir, voice, txt_path, ts_path, key, out_mp4 = argv[:6]
FPS = 24


def block(path, key):
    lines, on = [], False
    for raw in open(path, encoding="latin-1"):
        line = raw.rstrip("\n")
        if line.startswith("#("):
            if on:
                break
            on = line.split(")")[0] == f"#({key}"
            continue
        if on and line.strip():
            lines.append(line.strip())
    return lines


pages = block(txt_path, key)
timing = []
for raw in (open(ts_path, encoding="utf-8") if os.path.exists(ts_path) else []):
    if raw.startswith(f"#({key})"):
        timing = [int(x) for x in raw.split(")", 1)[1].strip().split(",") if x.strip()]
snd = aud.Sound(voice)
clip_ms = 1000 * snd.length / snd.specs[0]
print(f"{len(pages)} pages, {len(timing)} timings, clip {clip_ms/1000:.2f}s", flush=True)

frames = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
scene = bpy.context.scene
scene.render.fps = FPS
scene.frame_start, scene.frame_end = 1, len(frames)
scene.render.resolution_x, scene.render.resolution_y = 1280, 720
se = scene.sequence_editor_create()
strips = se.strips if hasattr(se, "strips") else se.sequences

img = strips.new_image("frames", os.path.join(frames_dir, frames[0]), channel=1, frame_start=1)
for f in frames[1:]:
    img.elements.append(f)
strips.new_sound("voice", voice, channel=2, frame_start=1)

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
font = bpy.data.fonts.load(FONT) if os.path.exists(FONT) else None
if not timing and pages:  # no timing file: share the clip between pages by text length
    n = sum(len(x) for x in pages)
    timing = [clip_ms * len(x) / n for x in pages]
start = 0.0
for i, text in enumerate(pages):
    dur = timing[i] if i < len(timing) else max(1500.0, clip_ms - start)
    f0 = 1 + int(round(start / 1000 * FPS))
    f1 = min(len(frames), 1 + int(round((start + dur) / 1000 * FPS)))
    s = strips.new_effect(f"page{i:02d}", "TEXT", channel=3 + i % 2, frame_start=f0, frame_end=max(f0 + 1, f1))
    s.text = text
    if font:
        s.font = font
    s.font_size = 32
    s.color = (1, 1, 1, 1)
    s.use_shadow = True
    s.shadow_color = (0, 0, 0, 1)
    s.location = (0.5, 0.955)
    s.anchor_x, s.anchor_y = "CENTER", "TOP"
    if hasattr(s, "alignment_x"):
        s.alignment_x = "CENTER"
    s.wrap_width = 0.86
    s.use_box = True
    s.box_color = (0, 0, 0, 0.45)
    s.box_margin = 0.012
    start += dur

r = scene.render
if out_mp4.endswith(".png"):  # still check of the subtitle styling: <out>.png [frame]
    scene.frame_set(int(argv[6]) if len(argv) > 6 else 30)
    r.filepath = os.path.abspath(out_mp4)
    bpy.ops.render.render(write_still=True)
    print("WROTE", out_mp4, flush=True)
    sys.exit(0)
r.image_settings.file_format = "FFMPEG"
r.ffmpeg.format = "MPEG4"
r.ffmpeg.codec = "H264"
r.ffmpeg.constant_rate_factor = "HIGH"
r.ffmpeg.ffmpeg_preset = "GOOD"
r.ffmpeg.audio_codec = "AAC"
r.ffmpeg.audio_bitrate = 160
r.ffmpeg.audio_mixrate = 48000
r.ffmpeg.audio_channels = "STEREO"
r.filepath = os.path.abspath(out_mp4)
r.use_file_extension = False
bpy.ops.render.render(animation=True)
print("WROTE", out_mp4, flush=True)
