"""Extract each comm character's sprite animation table and draw where it animates.

python tools/game_anims.py <uqm_checkout> <out_root>

For every race module in rust/src/comm/races that loads comm.<name>.graphics, this
reads num_animations, the ambient slots, the talk and transition descriptors
(animation(start, frames, flags, (rate, rand), (restart, rand)) calls, including
the simple `for (index, start) in [...]` loops some modules use) and joins them
with the frame offsets and sizes in content/base/comm/<name>/<name>.ani.

Writes <out_root>/<name>/game_anims.json and <out_root>/<name>/game_regions.png:
the base portrait at 3x with a labelled box per animation slot, plus a strip of
each slot's frames composited over the base so you can see what moves.
Timings are in game ticks (840 per second). Flags: RANDOM 1, CIRCULAR 2, YOYO 4,
WAIT_TALKING 8, COLOR (palette cycling) 16.
"""
import glob
import json
import os
import re
import sys

from PIL import Image, ImageDraw, ImageFont

uqm, out_root = sys.argv[1], sys.argv[2]
races_dir = os.path.join(uqm, "rust/src/comm/races")
content = os.path.join(uqm, "sc2/content/base/comm")
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
NUM = r"\s*(-?\d+)\s*"
CALL = rf"animation\({NUM},{NUM},([^,]+),\s*\({NUM},{NUM}\),\s*\({NUM},{NUM}\)\)"
FLAGS = {1: "random", 2: "circular", 4: "yoyo", 8: "wait_talking", 16: "palette_cycle", 32: "intro"}


def ev(expr):
    expr = expr.strip()
    return int(eval(expr, {"__builtins__": {}}, {})) if re.fullmatch(r"[\d\s<|()]+", expr) else 0


def desc(m):
    s, n, fl, r0, r1, q0, q1 = m
    f = ev(fl)
    return {"start": int(s), "frames": int(n), "flags": f, "flag_names": [v for k, v in FLAGS.items() if f & k],
            "frame_ticks": [int(r0), int(r1)], "restart_ticks": [int(q0), int(q1)]}


def parse(src):
    out = {"ambient": {}}
    m = re.search(r"num_animations:\s*(\d+)", src)
    out["num_animations"] = int(m.group(1)) if m else None
    for m in re.finditer(rf"alien_ambient_array\[(\d+)\]\s*=\s*(?:\{{\s*let mut a\s*=\s*)?{CALL}", src):
        out["ambient"][int(m.group(1))] = desc(m.groups()[1:])
    # spec tables: let specs = [(start, frames, flags, (r, r), (q, q), block), ...]; for (index, ...) in specs
    m = re.search(r"(?:let specs = |in )\[(\s*\(\s*\d+,.*?)\]\s*(?:;|\.into_iter)", src, re.S)
    if m and re.search(r"alien_ambient_array\[(?:index|i)\]\s*=\s*animation\(start", src):
        row = rf"\({NUM},{NUM},([^,]+),\s*\({NUM},{NUM}\),\s*\({NUM},{NUM}\)"
        for k, g in enumerate(re.findall(row, m.group(1))):
            out["ambient"][k] = desc(g)
    # loops: for (index, start) in [a, b].into_iter().enumerate() { d.alien_ambient_array[index + K] = animation(start, N, ...
    for m in re.finditer(r"for \((?:index|i), (\w+)\) in \[([^\]]*)\]\.into_iter\(\)\.enumerate\(\) \{\s*d\.alien_ambient_array\[(?:index|i) \+ (\d+)\] = animation\((\w+),\s*(\w+),([^,]+),\s*\(\s*(\d+),\s*(\d+)\),\s*\(\s*(\d+),\s*(\d+)\)\)", src):
        var, items, off = m.group(1), m.group(2), int(m.group(3))
        for k, it in enumerate(re.findall(r"\(([^)]*)\)|(\d+)", items)):
            vals = [int(x) for x in (it[0].split(",") if it[0] else [it[1]])]
            start, frames = (vals[0], vals[1]) if len(vals) > 1 else (vals[0], int(m.group(5)))
            out["ambient"][off + k] = desc((start, frames, m.group(6), m.group(7), m.group(8), m.group(9), m.group(10)))
    for key in ("talk", "transition"):
        m = re.search(rf"alien_{key}_desc\s*=\s*{CALL}", src)
        if m:
            out[key] = desc(m.groups())
    out["ambient"] = [out["ambient"][k] | {"slot": k} for k in sorted(out["ambient"])]
    return out


results = {}
for f in sorted(glob.glob(os.path.join(races_dir, "*.rs"))):
    src = open(f).read()
    sub = os.path.join(races_dir, os.path.basename(f)[:-3], "descriptor.rs")
    if os.path.exists(sub):
        src += open(sub).read()
    m = re.search(r'comm\.(\w+)\.graphics', src)
    if not m or "parity" in f:
        continue
    name = m.group(1)
    ani_path = os.path.join(content, name, f"{name}.ani")
    if not os.path.exists(ani_path):
        continue
    t = parse(src)
    score = len(t["ambient"]) + (t.get("talk") or {}).get("frames", 0)
    if name in results and results[name] >= score:
        continue
    results[name] = score
    rows = [l.split() for l in open(ani_path) if l.strip()]
    frames = []
    for r in rows:
        im = Image.open(os.path.join(content, name, r[0]))
        frames.append({"file": r[0], "x": -int(r[3]), "y": -int(r[4]), "w": im.width, "h": im.height})
    t["module"] = os.path.basename(f)
    t["frames"] = frames
    d = os.path.join(out_root, name)
    os.makedirs(d, exist_ok=True)
    json.dump(t, open(os.path.join(d, "game_anims.json"), "w"), indent=1)

    S = 3
    base = Image.open(os.path.join(content, name, rows[0][0])).convert("RGBA")
    slots = [(f"a{a['slot']}", a) for a in t["ambient"]] + [(k, t[k]) for k in ("talk", "transition") if k in t and t[k]["frames"]]
    strip_h = 70
    sheet = Image.new("RGB", (base.width * S, base.height * S + strip_h * len(slots) + 4), (25, 25, 25))
    big = base.resize((base.width * S, base.height * S), Image.NEAREST)
    sheet.paste(big, (0, 0))
    dr = ImageDraw.Draw(sheet)
    cols = [(255, 0, 255), (0, 255, 255), (255, 255, 0), (0, 255, 0), (255, 128, 0), (128, 128, 255), (255, 80, 80)]
    for k, (lab, a) in enumerate(slots):
        c = cols[k % len(cols)]
        idx = [i for i in range(a["start"], a["start"] + a["frames"]) if i < len(frames)]
        if not idx:
            continue
        x0 = min(frames[i]["x"] for i in idx); y0 = min(frames[i]["y"] for i in idx)
        x1 = max(frames[i]["x"] + frames[i]["w"] for i in idx); y1 = max(frames[i]["y"] + frames[i]["h"] for i in idx)
        dr.rectangle([x0 * S, y0 * S, x1 * S - 1, y1 * S - 1], outline=c, width=2)
        dr.text((x0 * S + 3, y0 * S + 2), lab, fill=c, font=FONT)
        # frame strip: region crop of base+frame, scaled to strip height
        y = base.height * S + 4 + k * strip_h
        dr.text((4, y + 2), f"{lab} {'/'.join(a['flag_names']) or '-'} {a['frame_ticks'][0]}t", fill=c, font=FONT)
        x = 4
        for i in idx[:10]:
            comp = base.copy()
            fr = Image.open(os.path.join(content, name, rows[i][0])).convert("RGBA")
            comp.alpha_composite(fr, (frames[i]["x"], frames[i]["y"]))
            crop = comp.crop((x0, y0, x1, y1))
            sc = min((strip_h - 22) / crop.height, 160 / crop.width)
            crop = crop.resize((max(1, int(crop.width * sc)), max(1, int(crop.height * sc))), Image.NEAREST)
            sheet.paste(crop.convert("RGB"), (x, y + 18))
            x += crop.width + 4
            if x > sheet.width - 60:
                break
    sheet.save(os.path.join(d, "game_regions.png"))
    print(f"{name:12s} {t['module']:12s} slots {len(t['ambient'])}/{t['num_animations']} "
          f"talk {t.get('talk', {}).get('frames')} transition {t.get('transition', {}).get('frames')}")
