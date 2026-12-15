"""Recompute the original Commander speech motion and express it on the head's own ARKit shape keys.

Audio analysis, viseme tracks, drive_face gains and blink track are copied from tools/comm_video.py (lines 1002-1080,
1722-1742, 155-170) with the same parameters as the Nov-5 video (commander-001.ogg, FPS 24, seed 7, speaker=true).
The seven viseme channels + jawOpen are mapped to ARKit key weights with the COMBOS table of tools/ict_export.py
(JAW default 0.3, which is what the exporter used unless --jaw was given; the original command line is not recorded).
Weights are linear in the key deltas, so summing ARKit weights equals the exported combined shape keys.
Writes speech_tracks.json (per-frame weights) and speech_tracks_summary.json.
"""
import json, math, os, sys
import aud
import numpy as np
F = sys.argv[sys.argv.index("--") + 1]
VOICE = os.environ.get("UQM_VOICE_FILE")
if not VOICE:
    raise SystemExit("Set UQM_VOICE_FILE to the externally supplied Commander OGG")
FPS = 24
SEED = 7
JAW = 0.3

def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)

def blink_track(rng, duration, first=(0.3, 2.0), gap=(1.0, 4.0), double=0.15):
    keys, tb = [], rng.uniform(*first)
    while tb < duration + 1:
        for rep in range(2 if rng.random() < double else 1):
            t0 = tb + rep * 0.38
            keys += [(t0, 0.0), (t0 + 0.08, 1.0), (t0 + 0.15, 1.0), (t0 + 0.30, 0.0)]
        tb += rng.uniform(*gap)
    return keys

def blink_curve(keys, t):
    tk = np.array([k[0] for k in keys]); vk = np.array([k[1] for k in keys])
    out = np.interp(t, tk, vk, left=0.0, right=0.0); return out * out * (3 - 2 * out)

def follow(x, up=0.6, down=0.3):
    y = np.zeros_like(x)
    for i in range(1, len(x)):
        y[i] = y[i - 1] + (up if x[i] > y[i - 1] else down) * (x[i] - y[i - 1])
    return y

snd = aud.Sound(VOICE)
rate = snd.specs[0]
samples = snd.data()[:, 0].astype(np.float64)
duration = len(samples) / rate
n_frames = int(math.ceil(duration * FPS)) + FPS
hop = rate / FPS
env = np.array([np.sqrt(np.mean(samples[int(i * hop):int((i + 1) * hop)] ** 2)) if int(i * hop) < len(samples) else 0.0 for i in range(n_frames)])
env = np.clip(env / max(1e-6, np.percentile(env[env > 0], 95)), 0, 1.3)
sm = np.zeros_like(env)
for i in range(1, len(env)):
    sm[i] = sm[i - 1] + (0.65 if env[i] > sm[i - 1] else 0.25) * (env[i] - sm[i - 1])
t = np.arange(n_frames) / FPS
_win = np.hanning(512); _fr = np.fft.rfftfreq(512, 1 / rate); _band = (_fr > 250) & (_fr < 4000)
cent = np.zeros(n_frames); sib = np.zeros(n_frames)
for i in range(n_frames):
    seg_ = samples[int(i * hop):int(i * hop) + 512]
    if len(seg_) < 512: continue
    mag = np.abs(np.fft.rfft(seg_ * _win))
    cent[i] = (_fr[_band] * mag[_band]).sum() / max(mag[_band].sum(), 1e-9)
    sib[i] = mag[_fr > 4000].sum() / max(mag[_fr > 200].sum(), 1e-9)
voiced = env > 0.12
med = np.median(cent[voiced]); spread = max(np.subtract(*np.percentile(cent[voiced], [75, 25])), 1.0)
zc = np.where(voiced, (cent - med) / spread, 0.0)
sib_n = np.clip((sib - np.percentile(sib[voiced], 70)) / max(np.percentile(sib[voiced], 95), 1e-6), 0, 1)
local_max = np.maximum.reduce([np.roll(sm, k) for k in range(-3, 4)])
closure = np.clip((local_max - sm) / np.maximum(local_max, 1e-6) - 0.45, 0, 1) * (local_max > 0.3)
VISEMES = {
    "aa_ah_ax_01": follow(np.clip(sm * (1 - np.abs(zc) / 2), 0, 1)),
    "ey_eh_uh_04": follow(np.clip(zc, 0, 1.5) / 1.5 * sm),
    "y_iy_ih_ix_06": follow(np.clip(zc - 0.8, 0, 1) * sm),
    "ow_08": follow(np.clip(-zc, 0, 1.5) / 1.5 * sm),
    "w_uw_07": follow(np.clip(-zc - 0.8, 0, 1) * sm),
    "s_z_15": follow(sib_n * np.clip(env * 2, 0, 1)),
    "p_b_m_21": follow(closure, up=0.8, down=0.5),
}
gain = {"ey_eh_uh_04": 0.45, "y_iy_ih_ix_06": 0.3, "s_z_15": 0.45, "aa_ah_ax_01": 0.85}
tracks = {n: tr * gain.get(n, 1.0) for n, tr in VISEMES.items()}
tracks["jawOpen"] = follow(np.clip(0.42 * sm, 0, 0.42))
tracks = {n: np.clip(v, 0, 1) for n, v in tracks.items()}
bc = blink_curve(blink_track(np.random.default_rng(SEED * 100), duration, gap=(2.0, 5.0)), t)
tracks["blink"] = np.clip(bc, 0, 1)

def both(name, w): return {name + "_L": w, name + "_R": w}
COMBOS = {
    "aa_ah_ax_01": {"jawOpen": 0.13, **both("mouthLowerDown", 0.2)},
    "ey_eh_uh_04": {"jawOpen": 0.06, **both("mouthStretch", 0.25), **both("mouthSmile", 0.1)},
    "y_iy_ih_ix_06": {"jawOpen": 0.03, **both("mouthStretch", 0.3), **both("mouthSmile", 0.15)},
    "ow_08": {"jawOpen": 0.09, "mouthFunnel": 0.45},
    "w_uw_07": {"jawOpen": 0.06, "mouthPucker": 0.6, "mouthFunnel": 0.2},
    "s_z_15": {"jawOpen": 0.03, **both("mouthStretch", 0.25), **both("mouthUpperUp", 0.15)},
    "p_b_m_21": {"mouthClose": 0.25, **both("mouthPress", 0.5)},
    "jawOpen": {"jawOpen": JAW},
    "blink": {**both("eyeBlink", 1.0), **both("eyeSquint", 0.2)},
}
keys = sorted({k for c in COMBOS.values() for k in c})
W = np.zeros((n_frames, len(keys)))
for name, tr in tracks.items():
    for k, w in COMBOS[name].items():
        W[:, keys.index(k)] += tr * w
W = np.clip(W, 0, 1)
json.dump({"fps": FPS, "n_frames": n_frames, "duration_s": duration, "keys": keys, "weights": np.round(W, 5).tolist()}, open(F + "/speech_tracks.json", "w"))
ji = keys.index("jawOpen")
last_voiced = int(np.where(env > 0.12)[0].max())
summary = dict(duration_s=duration, n_frames=n_frames, last_voiced_frame=last_voiced, rate=rate, jaw_scale=JAW,
               viseme_track_max={n: round(float(v.max()), 3) for n, v in tracks.items()},
               arkit_weight_max={k: round(float(W[:, i].max()), 3) for i, k in enumerate(keys)},
               frame_max_jaw=int(W[:, ji].argmax()), frame_min_sm_in_speech=int(np.where(voiced, sm, 9).argmin()),
               frame_max_closure=int(tracks["p_b_m_21"].argmax()), frame_max_blink=int(tracks["blink"].argmax()),
               frame_max_ow=int(tracks["ow_08"].argmax()), frame_max_aa=int(tracks["aa_ah_ax_01"].argmax()),
               frame_max_ey=int(tracks["ey_eh_uh_04"].argmax()), blink_frames=[int(i) for i in np.where(tracks["blink"] > 0.9)[0]][:40])
json.dump(summary, open(F + "/speech_tracks_summary.json", "w"), indent=1)
print("TRACKS", json.dumps(summary))
