"""Pick key frames from a rendered comm video and lay them out for review.

python tools/review_frames.py <video.blend> <frames_dir> <voice.ogg> <out.png>

Chooses: the first frame, the quietest frame inside the speech, the three loudest
syllables (mouth or glow fully driven), and frames spread evenly through the clip
(which catch blinks and the ambient part motions), 10 in all, labelled with their
frame number and voice loudness. <video.blend> is unused but kept for symmetry
with the other steps.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_, frames_dir, voice, out = sys.argv[1:5]
FPS = 24
files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
n = len(files)
# decode the ogg to raw samples with Blender's bundled audio (no extra Python deps)
blender = os.path.abspath("blender/blender")
with tempfile.TemporaryDirectory() as td:
    raw = os.path.join(td, "env.npy")
    code = ("import aud, numpy as np, sys; s = aud.Sound(sys.argv[-2]); d = s.data()[:, 0]; r = s.specs[0];"
            f"h = r / {FPS}; n = {n};"
            "e = [float(np.sqrt(np.mean(d[int(i*h):int((i+1)*h)]**2))) if int(i*h) < len(d) else 0.0 for i in range(n)];"
            "np.save(sys.argv[-1], np.array(e))")
    subprocess.run([blender, "-b", "--python-expr", code, "--", voice, raw], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    env = np.load(raw)
env = env / max(env.max(), 1e-9)
speech = np.where(env > 0.05)[0]
picks = {0: "start"}
if len(speech):
    lo, hi = speech.min(), speech.max()
    inner = np.arange(lo, hi + 1)
    q = inner[np.argmin(env[inner])]
    picks[int(q)] = "quiet"
    for f in np.argsort(env)[::-1]:
        if sum(1 for v in picks.values() if v == "loud") >= 3:
            break
        if all(abs(int(f) - k) > FPS for k in picks):
            picks[int(f)] = "loud"
for f in np.linspace(FPS, n - FPS, 10).astype(int):
    if len(picks) >= 10:
        break
    if all(abs(int(f) - k) > FPS // 2 for k in picks):
        picks[int(f)] = "mid"
order = sorted(picks)[:10]
W, H = 640, 360
sheet = Image.new("RGB", (W * 5, (H + 26) * 2), (20, 20, 24))
d = ImageDraw.Draw(sheet)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
for i, f in enumerate(order):
    im = Image.open(os.path.join(frames_dir, files[f])).convert("RGB").resize((W, H), Image.LANCZOS)
    x, y = (i % 5) * W, (i // 5) * (H + 26)
    sheet.paste(im, (x, y + 26))
    d.text((x + 6, y + 3), f"frame {f + 1}  {picks[f]}  voice {env[f]:.2f}", fill=(255, 220, 120), font=font)
sheet.save(out)
small = sheet.copy()
small.thumbnail((1600, 1600))
small.save(os.path.splitext(out)[0] + ".look.jpg", quality=82)
print(f"wrote {out}: frames {[f + 1 for f in order]}")
