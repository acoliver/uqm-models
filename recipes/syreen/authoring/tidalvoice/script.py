"""Bake original Syreen dialogue onto Talana's native posed mesh."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import wave

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

Q = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
ROOT = Q
SOURCE = HERE / "source"
FFMPEG = Q.parents[1] / "human-lab/pose-system/repair/model-study/facet/radio/ffmpeg"
FPS = 24


def decode(line: str) -> tuple[Path, np.ndarray, int]:
    wav = HERE / f"{line}.wav"
    subprocess.run([str(FFMPEG), "-y", "-v", "error", "-i", str(SOURCE / f"syreen-{line}.ogg"),
                    "-ac", "1", "-ar", "24000", "-sample_fmt", "s16", str(wav)], check=True)
    with wave.open(str(wav), "rb") as stream:
        rate, frames = stream.getframerate(), stream.getnframes()
        samples = np.frombuffer(stream.readframes(frames), dtype="<i2").astype(np.float32) / 32768.0
    return wav, samples, rate


def word_intervals(line: str, n: int) -> list[tuple[str, float, float]]:
    if line == "003":
        return [("Yes", 0.08, 0.48), ("Captain", 0.55, n / FPS - 0.08)]
    motion = json.loads((ROOT / "keelvoice/motion.json").read_text())
    if motion["source"] != "syreen-040.ogg":
        raise ValueError("040 word timing source does not match this audio")
    rows = motion["frames"]
    found = []
    start = None
    word = None
    for row in rows + [{"time": n / FPS, "word": None}]:
        label = row["word"]
        if label != word:
            if word:
                found.append((str(word).strip(",.!?"), start, row["time"]))
            word, start = (label, row["time"]) if label else (None, None)
    return found


def phoneme_shape(char: str) -> tuple[float, float, float]:
    c = char.lower()
    if c in "bmp":
        return 0.0, 0.0, 0.0
    if c in "ou":
        return 0.42, 0.85, 0.12
    if c in "a":
        return 0.82, 0.08, 0.24
    if c in "eiy":
        return 0.34, 0.08, 0.72
    if c in "fv":
        return 0.09, 0.02, 0.45
    if c in "tdnlsz":
        return 0.2, 0.0, 0.48
    return 0.27, 0.1, 0.34


def speech_controls(line: str, samples: np.ndarray, rate: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    rms = np.zeros(n, dtype=np.float32)
    for frame in range(n):
        block = samples[round(frame * rate / FPS):round((frame + 1) * rate / FPS)]
        if len(block):
            rms[frame] = np.sqrt(np.mean(block * block))
    # Use the original waveform to gate quiet intervals and modulate jaw travel.
    scale = max(float(np.percentile(rms[rms > 1e-5], 80)), 1e-4) if np.any(rms > 1e-5) else 1.0
    energy = np.clip(rms / scale, 0.0, 1.0)
    controls = np.zeros((n, 4), dtype=np.float32)
    for word, begin, end in word_intervals(line, n):
        word = "".join(c for c in word if c.isalpha())
        if not word or end <= begin:
            continue
        weights = np.array([1.7 if c.lower() in "aeiouy" else 1.0 for c in word])
        edges = begin + (end - begin) * np.r_[0.0, np.cumsum(weights) / weights.sum()]
        for j, char in enumerate(word):
            lo, hi = edges[j], edges[j + 1]
            first, last = max(0, int(np.floor(lo * FPS))), min(n, int(np.ceil(hi * FPS)))
            aperture, rounding, spread = phoneme_shape(char)
            if first >= last:
                continue
            # Stops close before release. Vowels carry the jaw, with plosive closure retained.
            for f in range(first, last):
                t = (f / FPS - lo) / max(hi - lo, 1e-6)
                envelope = min(1.0, max(0.0, min(t / 0.18, (1.0 - t) / 0.16)))
                if char.lower() in "bmp" or energy[f] < 0.075:
                    envelope = 0.0
                controls[f, 0] = max(controls[f, 0], aperture * envelope * (0.52 + 0.48 * energy[f]))
                controls[f, 1] = max(controls[f, 1], rounding * envelope)
                controls[f, 2] = max(controls[f, 2], spread * envelope)
                controls[f, 3] = max(controls[f, 3], 0.16 * envelope)
    controls[:, 0] = gaussian_filter1d(controls[:, 0], 0.55, mode="nearest")
    # M/B/P require an unmistakable seal, even at low frame rates.
    for word, begin, end in word_intervals(line, n):
        clean = "".join(c for c in word if c.isalpha()).lower()
        if not clean:
            continue
        weights = np.array([1.7 if c in "aeiouy" else 1.0 for c in clean])
        edges = begin + (end - begin) * np.r_[0.0, np.cumsum(weights) / weights.sum()]
        for i, char in enumerate(clean):
            if char in "bmp":
                center = int(round((edges[i] + edges[i + 1]) * 0.5 * FPS))
                controls[max(0, center - 1):min(n, center + 2), :] = 0
    return controls, rms


def _mouth_delta(coords: np.ndarray, control: np.ndarray, audio: float) -> np.ndarray:
    aperture, rounding, spread, smile = np.clip(control, 0, 1)
    x, y, z = coords.T
    seam_ids = np.asarray(sculpt._SEAM, dtype=np.int64)
    sx, sy = coords[seam_ids, :2].T
    seam = CubicSpline(sx, sy, bc_type="natural")(np.clip(x, sx[0], sx[-1]))
    t = y - seam
    width = np.exp(-((x - 3.0) / 30.0) ** 4)
    focus = np.clip(1.0 - (np.abs(x - 3.0) / 38.0) ** 2, 0.0, 1.0) ** 2
    envelope = np.clip((z - 112.0) / 9.0, 0.0, 1.0) * np.clip((158.0 - z) / 12.0, 0.0, 1.0)
    support = (np.abs(x) < 48.0) & (y > 1510.0) & (y < 1600.0) & (z > 105.0)
    amount = 23.0 * float(aperture) * (0.78 + 0.44 * float(audio))
    lower = np.clip((t + 32.0) / 32.0, 0.0, 1.0) * np.clip((2.0 - t) / 15.0, 0.0, 1.0)
    upper = np.clip((t + 1.0) / 12.0, 0.0, 1.0) * np.clip((30.0 - t) / 25.0, 0.0, 1.0)
    delta = np.zeros_like(coords, dtype=np.float64)
    delta[:, 1] -= amount * lower * focus * envelope * support
    delta[:, 1] += 1.5 * float(aperture) * upper * focus * envelope * support
    delta[:, 0] += np.sign(x - 3.0) * (4.4 * float(spread) + 2.0 * float(smile)) * focus * envelope * support
    delta[:, 0] -= 2.8 * float(rounding) * (x - 3.0) / 38.0 * focus * envelope * support
    delta[:, 2] += 4.0 * float(rounding) * width * focus * envelope * support
    return delta


def bake(line: str, motion: dict, studio: dict) -> dict[str, np.ndarray]:
    wav, samples, rate = decode(line)
    n = round(len(samples) / rate * FPS)
    indices = np.rint(np.linspace(0, len(motion["v"]) - 1, n)).astype(np.int32)
    controls, rms = speech_controls(line, samples, rate, n)
    names = studio["names"].astype(str)
    head = int(np.flatnonzero(names == "c_head")[0])
    bind = studio["studio_rest_head_state"]
    bind_q = Rotation.from_quat(bind[3:7])
    origin = bind[:3] * 10.0 - studio["rest_joints"][head]
    coords = studio["rest"].astype(np.float64) + origin
    sculpt_delta = sculpt._field(coords)
    mask = ((np.abs(coords[:, 0]) < 48) & (coords[:, 1] > 1510) &
            (coords[:, 1] < 1600) & (coords[:, 2] > 105))
    sculpt_delta[~mask] = 0
    local_closed = bind_q.inv().apply(sculpt_delta)
    base = motion["v"][indices]
    vertices = base.copy()
    oral0, oral_f, oral_rgb = teeth_mesh(origin)
    oral = np.empty((n, len(oral0), 3), np.float32)
    oral_local = bind_q.inv().apply(oral0 - bind[:3] * 10.0)
    for f, source_i in enumerate(indices):
        body_q = Rotation.from_quat(motion["state"][source_i, head, 3:7])
        # Start from the authored, closed-lip shape on every frame; animate only real mesh vertices.
        speech = _mouth_delta(coords, controls[f], float(np.clip(rms[min(f, len(rms)-1)] / max(rms.max(), 1e-5), 0, 1)))
        vertices[f] = base[f] + body_q.apply(local_closed + bind_q.inv().apply(speech))
        teeth = oral_local.copy()
        aperture, _, spread, smile = controls[f]
        lower = oral0[:, 1] < 1553.0
        teeth[lower, 1] -= 23.0 * float(aperture)
        teeth[:, 0] += np.sign(oral0[:, 0] - origin[0] - 3.0) * (4.4 * spread + 2.0 * smile)
        head_offset = motion["state"][source_i, head, :3] * 10 - motion["state"][source_i, 1, :3] * 10
        oral[f] = body_q.apply(teeth) + head_offset
        oral[f, :, 2] -= 6.0
    return {"v": vertices.astype(np.float32), "oral": oral, "oral_f": oral_f,
            "oral_rgb": oral_rgb, "indices": indices, "aperture": controls[:, 0],
            "controls": controls, "audio_rms": rms}


def teeth_mesh(origin: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers = np.linspace(-22.0, 22.0, 8)
    verts, faces, colors = [], [], []
    for edge_y, inward in ((1553.8, -4.5), (1551.4, 4.5)):
        for cx in centers:
            half, arch, z = (2.25 if abs(cx) < 16 else 2.0), (cx / 25) ** 2, 132.0 + 2 * (cx / 25) ** 2
            y = edge_y + (1 if inward < 0 else -1) * arch
            base = len(verts)
            verts.extend(((cx-half, y, z), (cx+half, y, z), (cx-half, y+inward, z+.6), (cx+half, y+inward, z+.6)))
            colors.extend(((238,231,211), (238,231,211), (250,245,228), (250,245,228)))
            faces.extend(((base,base+1,base+2),(base+1,base+3,base+2)))
    return np.asarray(verts,np.float32), np.asarray(faces,np.int32), np.asarray(colors,np.uint8)


def render(line: str, frame: int, data: dict[str, np.ndarray], studio: dict, motion: dict) -> None:
    port = np.load(ROOT / "port/talana.npz", allow_pickle=False)
    head = int(np.flatnonzero(studio["names"].astype(str) == "c_head")[0])
    state = motion["state"][data["indices"][frame]]
    body, bind = state[head], studio["studio_rest_head_state"]
    qb, qbind = Rotation.from_quat(body[3:7]), Rotation.from_quat(bind[3:7])
    offset = body[:3] * 10 - state[1, :3] * 10
    native = qbind.apply(qb.inv().apply(data["v"][frame] - offset)) + bind[:3] * 10
    cam = port["camera"]
    proj = native @ cam[:3] + cam[3]
    mask = ((np.abs(native[:,0]) < 110) & (native[:,1] > 1435) & (native[:,1] < 1665) & (native[:,2] > 45))
    faces = studio["f"].astype(np.int32); tri = faces[mask[faces].all(axis=1)]
    focal = (np.array([0.,1555.,130.]) @ cam[:3] + cam[3])[:2]
    xy = np.column_stack((400 + (proj[:,0]-focal[0])*1.65, 350 + (proj[:,1]-focal[1])*1.65))
    image = Image.new("RGB", (800,700), (18,23,33)); draw = ImageDraw.Draw(image)
    for face in tri[np.argsort(proj[tri,2].mean(axis=1))]:
        p = native[face]; normal=np.cross(p[1]-p[0],p[2]-p[0]); light=max(0.,float(normal[2]/(np.linalg.norm(normal)+1e-9)))
        shade=int(78+76*light); draw.polygon([tuple(xy[i]) for i in face],fill=(shade-18,shade+2,shade+25))
    if data["aperture"][frame] > .02:
        oral_native=qbind.apply(qb.inv().apply(data["oral"][frame]-offset))+bind[:3]*10
        op=oral_native@cam[:3]+cam[3]; oxy=np.column_stack((400+(op[:,0]-focal[0])*1.65,350+(op[:,1]-focal[1])*1.65))
        for face in data["oral_f"]: draw.polygon([tuple(oxy[i]) for i in face],fill=tuple(data["oral_rgb"][face].mean(axis=0).astype(int)))
    draw.text((15,15),f"{line} frame {frame} aperture {data['aperture'][frame]:.2f}",fill=(235,238,242))
    image.save(HERE / f"{line}-{frame:03}.png")


def main() -> None:
    import sys
    sys.path.insert(0, str(ROOT / "mouth"))
    global sculpt
    import sculpt
    motion_file=np.load(ROOT/"keelmove/motion.npz",allow_pickle=False)
    studio_file=np.load(ROOT/"studio/shoal/posed.npz",allow_pickle=False)
    motion={k:motion_file[k] for k in ("v","state")}
    studio={k:studio_file[k] for k in ("rest","names","rest_joints","studio_rest_head_state","f")}
    for line in ("003","040"):
        result=bake(line,motion,studio)
        np.savez_compressed(HERE/f"{line}.npz",**result)
        active=np.flatnonzero(result["aperture"]>.15)
        closed=np.flatnonzero(result["aperture"]<.02)
        render(line,int(closed[0]),result,studio,motion)
        render(line,int(active[np.argmax(result['aperture'][active])]),result,studio,motion)
        print(f"{line}: frames={len(result['indices'])} open={len(active)} closed={len(closed)}")


if __name__ == "__main__":
    main()
