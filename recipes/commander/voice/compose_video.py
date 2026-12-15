"""Blender VSE: PNG sequence + the original voice line -> mp4 (H.264/AAC). Writes only the given mp4.

  run_blender.sh --empty compose_video.py <log> <frames_dir> <first_frame_1based> <last_frame_1based> <out.mp4> [--audio-offset-frames 0]
"""
import os, sys
import bpy
a = sys.argv[sys.argv.index("--") + 1:]
F, D, f0, f1, OUT = a[0], a[1], int(a[2]), int(a[3]), a[4]
VOICE = os.environ.get("UQM_VOICE_FILE")
if not VOICE:
    raise SystemExit("Set UQM_VOICE_FILE to the externally supplied Commander OGG")
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = 24
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
n = f1 - f0 + 1
first = "%s/f%04d.png" % (D, f0)
im = bpy.data.images.load(first)
sc.render.resolution_x, sc.render.resolution_y = im.size[0], im.size[1]
sc.render.resolution_percentage = 100
sc.sequence_editor_create()
ss = sc.sequence_editor.sequences
st = ss.new_image("frames", first, channel=1, frame_start=1)
for k in range(f0 + 1, f1 + 1):
    st.elements.append("f%04d.png" % k)
st.frame_final_duration = n
if f0 == 1:
    ss.new_sound("voice", VOICE, channel=2, frame_start=1)
sc.frame_start, sc.frame_end = 1, n
r = sc.render
r.image_settings.file_format = "FFMPEG"
r.ffmpeg.format = "MPEG4"; r.ffmpeg.codec = "H264"; r.ffmpeg.constant_rate_factor = "HIGH"; r.ffmpeg.ffmpeg_preset = "GOOD"
r.ffmpeg.audio_codec = "AAC"; r.ffmpeg.audio_bitrate = 160; r.ffmpeg.audio_mixrate = 48000; r.ffmpeg.audio_channels = "STEREO"
r.filepath = OUT
r.use_file_extension = False
bpy.ops.render.render(animation=True)
print("WROTE", OUT, os.path.getsize(OUT))
