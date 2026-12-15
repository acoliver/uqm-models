"""Read a concept image's body pose with MediaPipe and write arm targets for build_human's crossed-arm fold.

    python concept_pose.py <image> <out.json> [--crop x0 y0 x1 y1] [--overlay out.png]

MediaPipe's pose landmarker gives metric 3D "world" landmarks (hips at the origin, x to the subject's left in image
terms, y down, z toward the camera negative). Each elbow and wrist is written relative to its own shoulder as
[out, forward, down] in units of shoulder width (the distance between the two shoulder landmarks), which
build_human scales to the built body. `out` is positive away from the body's midline, `forward` toward the camera.
"""
import json
import os
import sys

import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw

a = sys.argv[1:]
img_path, out_path = a[0], a[1]
im = Image.open(img_path).convert("RGB")
if "--crop" in a:
    i = a.index("--crop")
    x0, y0, x1, y1 = (float(v) for v in a[i + 1:i + 5])
    W, H = im.size
    im = im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))

MODEL = os.environ.get("UQM_POSE_LANDMARKER", "pose_landmarker_heavy.task")
opts = mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=MODEL),
                                             running_mode=mp.tasks.vision.RunningMode.IMAGE, num_poses=1)
with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as det:
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(im)))
if not res.pose_world_landmarks:
    sys.exit("no pose found")
wl = res.pose_world_landmarks[0]
P = np.array([[p.x, p.y, p.z] for p in wl])
vis = np.array([p.visibility for p in wl])
# MediaPipe indices: 11/12 shoulders (subject's left/right), 13/14 elbows, 15/16 wrists, 19/20 index finger tips
idx = {"l": (11, 13, 15, 19), "r": (12, 14, 16, 20)}
sw = float(np.linalg.norm(P[11] - P[12]))
mid_x = float((P[11, 0] + P[12, 0]) / 2)
out = {"shoulder_width_m": sw, "visibility": {}}
for s, (si, ei, wi, fi) in idx.items():
    S = P[si]
    rel = {}
    for name, j in (("elbow", ei), ("wrist", wi), ("finger", fi)):
        d = P[j] - S
        outward = np.sign(S[0] - mid_x)  # away from the midline
        rel[name] = [round(float(d[0] * outward / sw), 4), round(float(-d[2] / sw), 4), round(float(d[1] / sw), 4)]
        out["visibility"][f"{name}_{s}"] = round(float(vis[j]), 3)
    out[s] = rel
json.dump(out, open(out_path, "w"), indent=1)
print(json.dumps(out))

if "--overlay" in a:
    ov = im.copy()
    dr = ImageDraw.Draw(ov)
    lm = res.pose_landmarks[0]
    W, H = ov.size
    for chain in ((11, 13, 15, 19), (12, 14, 16, 20), (11, 12)):
        pts = [(lm[j].x * W, lm[j].y * H) for j in chain]
        dr.line(pts, fill=(255, 255, 0), width=4)
        for p in pts:
            dr.ellipse((p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6), outline=(0, 255, 255), width=3)
    ov.save(a[a.index("--overlay") + 1])
