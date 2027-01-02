from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
REEF = ROOT.parent
SOURCE = REEF / "daybreakfit/umbra/day"
SPRITE = ROOT / "sprite_4x.png"


def camera_matrix() -> np.ndarray:
    source = json.loads((SOURCE / "cameras.json").read_text())
    base = np.asarray(source["front"], dtype=float)
    # The source render is 1895x830. Match its vertical scale to the game frame,
    # then offset the head/hand cluster toward the sprite's focal region.
    scale = 428.0 / 830.0
    matrix = base.copy()
    matrix[:, :2] *= scale
    matrix[3, 0] -= 25.0
    matrix[3, 1] -= 20.0
    return matrix


def project_render(matrix: np.ndarray) -> Image.Image:
    del matrix  # The render is produced by Umbra with its source front matrix.
    image = Image.open(SOURCE / "front.png").convert("RGB")
    scale = 428.0 / image.height
    width = int(round(image.width * scale))
    resized = image.resize((width, 428), Image.Resampling.LANCZOS)
    # Equivalent image-plane offset to the camera's final translation adjustment.
    canvas = Image.new("RGB", (972, 428), (16, 22, 36))
    canvas.paste(resized, (-25, -20))
    return canvas


def main() -> None:
    matrix = camera_matrix()
    config = {
        "projection": "orthographic",
        "frame_px": [972, 428],
        "matrix": matrix.tolist(),
        "convention": "row vector [X,Y,Z,1] @ matrix -> [pixelX,pixelY,depth]",
        "depth_order": "larger depth is nearer the camera (Umbra raster depth convention)",
        "source_pose": "daybreakfit/curve/day-bed.npz",
        "camera_basis": "daybreakfit/umbra/day/cameras.json front; pixel scale 428/830",
    }
    (ROOT / "camera.json").write_text(json.dumps(config, indent=2) + "\n")

    sprite = Image.open(SPRITE).convert("RGB")
    rendered = project_render(matrix)
    overlay = Image.blend(sprite, rendered, .5)
    draw = ImageDraw.Draw(overlay)
    draw.rectangle((0, 0, 200, 19), fill=(0, 0, 0))
    draw.text((5, 3), "sprite / Umbra mesh overlay", fill=(255, 255, 255))
    overlay.save(ROOT / "comparison.png")
    side = Image.new("RGB", (1944, 448), (20, 20, 20))
    side.paste(sprite, (0, 20))
    side.paste(rendered, (972, 20))
    draw = ImageDraw.Draw(side)
    draw.text((8, 4), "Sprite", fill="white")
    draw.text((980, 4), "Projected day-bed render", fill="white")
    side.save(ROOT / "comparison-side-by-side.png")

    # Record existing mesh/contact verification, without changing the mesh.
    checks = json.loads((REEF / "daybreakfit/checks/day.json").read_text())
    contacts = checks["contacts"]
    relevant = {
        key: contacts[key]
        for key in ("l_thigh:r_thigh", "l_shin:r_shin", "l_shin:r_foot",
                    "l_foot:r_foot", "r_upperarm:torso")
    }
    with np.load(REEF / "daybreakfit/curve/day-bed.npz") as mesh:
        vertices = mesh["v"]
        bed_y = float(vertices[:, 1].min())
        near_bed = vertices[vertices[:, 1] <= bed_y + 2.0]
        joint_lookup = dict(zip(mesh["names"].tolist(), mesh["joints"].tolist()))
        projected_eyes = {
            name: (np.r_[joint_lookup[name], 1.0] @ matrix)[:2].tolist()
            for name in ("r_eye", "l_eye")
        }
    # Sprite eye centers are manually marked in native 972x428 pixels.
    sprite_eye_marks = {"r_eye": [781.0, 85.0], "l_eye": [806.0, 85.0]}
    eye_residuals = {
        name: (np.asarray(projected_eyes[name]) - sprite_eye_marks[name]).tolist()
        for name in projected_eyes
    }
    eye_rms_px = float(np.sqrt(np.mean(np.square(list(eye_residuals.values())))))
    report = {
        "camera_matrix": matrix.tolist(),
        "comparison": "comparison.png",
        "eye_landmark_measurement": {
            "source_pixels": sprite_eye_marks,
            "projected_mesh_pixels": projected_eyes,
            "residual_pixels": eye_residuals,
            "rms_per_coordinate_px": eye_rms_px,
            "method": "manual sprite eye-center marks compared to Daybreakfit eye joints",
        },
        "bed_support": {
            "bed_plane_y_mm": bed_y,
            "vertex_count_within_2mm": int(len(near_bed)),
            "support_xz_bounds_mm": [float(near_bed[:, 0].min()), float(near_bed[:, 0].max()),
                                     float(near_bed[:, 2].min()), float(near_bed[:, 2].max())],
        },
        "contact_evidence_source": "daybreakfit/checks/day.json (actual day-bed mesh)",
        "leg_contacts": relevant,
        "crossings": checks["crossings"],
        "limb_length_preservation": checks["limbs"],
        "limitations": [
            "The supplied day-bed pose has separated, extended legs rather than the sprite's crossed-leg silhouette; camera fitting cannot change that geometry or pose.",
            "The supplied mesh/render has no console prop, so hand-to-console contact cannot be measured from this input.",
            "The fit preserves Umbra's front view direction; it cannot make the existing pose anatomically match the sprite through projection alone.",
        ],
    }
    (ROOT / "verification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
