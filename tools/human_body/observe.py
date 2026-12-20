"""Extract confidence-bearing 2D and model-estimated 3D pose landmarks from images."""
import json
import os
import sys

import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw

NAMES = {"shoulder_l": 11, "shoulder_r": 12, "elbow_l": 13, "elbow_r": 14,
         "wrist_l": 15, "wrist_r": 16, "hip_l": 23, "hip_r": 24,
         "knee_l": 25, "knee_r": 26, "ankle_l": 27, "ankle_r": 28,
         "heel_l": 29, "heel_r": 30, "foot_l": 31, "foot_r": 32}


def observe(image_path, model_path, overlay_path=None):
    image = Image.open(image_path).convert("RGB")
    pixels = np.asarray(image)
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_poses=1)
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels))
    if not result.pose_landmarks:
        raise ValueError("no person detected in " + image_path)
    image_points = result.pose_landmarks[0]
    world_points = result.pose_world_landmarks[0] if result.pose_world_landmarks else None
    records = {}
    for name, index in NAMES.items():
        point = image_points[index]
        record = {"image_xy": [float(point.x), float(point.y)],
                  "pixel_xy": [float(point.x * image.width), float(point.y * image.height)],
                  "visibility": float(point.visibility), "presence": float(point.presence)}
        if world_points:
            w = world_points[index]
            record["mediapipe_world_estimate_m"] = [float(w.x), float(-w.y), float(-w.z)]
        records[name] = record
    if overlay_path:
        canvas = image.copy()
        draw = ImageDraw.Draw(canvas)
        for chain in ((11, 13, 15), (12, 14, 16), (11, 12, 23, 24), (23, 25, 27), (24, 26, 28)):
            pts = [(image_points[i].x * image.width, image_points[i].y * image.height) for i in chain]
            draw.line(pts, fill=(255, 235, 0), width=max(2, image.width // 500))
            for x, y in pts:
                r = max(3, image.width // 250)
                draw.ellipse((x-r, y-r, x+r, y+r), outline=(0, 255, 255), width=2)
        canvas.save(overlay_path)
    return {"image": os.path.abspath(image_path), "width": image.width, "height": image.height,
            "landmarks": records,
            "camera": {"model": "MediaPipe image/world estimate; calibrated camera unknown",
                       "projection": "unknown; no camera intrinsics provided"}}


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("usage: observe.py IMAGE POSE_MODEL [OVERLAY.png]")
    report = observe(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) == 4 else None)
    print(json.dumps(report, indent=2))
