"""Pick one voiced dialogue line per comm character for its demo video.

blender -b -P tools/pick_lines.py -- <uqm_content_dir> <out_root> [min_s] [max_s] <race> [<race> ...]

<uqm_content_dir> is sc2/content. For each race, reads base/comm/<race>/<race>.txt
(blocks of "#(KEY)<tab>file.ogg" followed by the subtitle text) and measures each
voice clip in addons/3dovoice/<race>/ with Blender's audio module. Picks the first
line (the earliest is usually the greeting) whose clip lasts between min_s and
max_s seconds (default 7-14), falling back to the clip closest to 10 s. Writes
<out_root>/<race>/line.json with key, ogg path, duration, text and the
.ts timing file path.
"""
import json
import os
import re
import sys

import aud

argv = sys.argv[sys.argv.index("--") + 1:]
content, out_root = argv[0], argv[1]
nums = [a for a in argv[2:4] if re.fullmatch(r"[\d.]+", a)]
lo, hi = (float(nums[0]), float(nums[1])) if len(nums) == 2 else (7.0, 14.0)
races = argv[2 + len(nums):]

for race in races:
    txt = os.path.join(content, "base/comm", race, f"{race}.txt")
    vdir = os.path.join(content, "addons/3dovoice", race)
    if not os.path.exists(txt):
        print(f"{race}: no {txt}")
        continue
    entries, cur = [], None
    for line in open(txt, encoding="latin-1"):
        m = re.match(r"#\((\w+)\)\s*(\S+\.ogg)?", line)
        if m:
            cur = {"key": m.group(1), "ogg": m.group(2), "text": []}
            entries.append(cur)
        elif cur is not None and line.strip():
            cur["text"].append(line.rstrip("\n"))
    best, fallback = None, None
    for e in entries:
        if not e["ogg"]:
            continue
        p = os.path.join(vdir, e["ogg"])
        if not os.path.exists(p):
            continue
        s = aud.Sound(p)
        try:
            dur = s.length / s.specs[0]
        except Exception:
            continue
        e.update(path=os.path.abspath(p), duration=round(dur, 2))
        if fallback is None or abs(dur - 10) < abs(fallback["duration"] - 10):
            fallback = e
        if lo <= dur <= hi:
            best = e
            break
    pick = best or fallback
    if not pick:
        print(f"{race}: no voiced lines")
        continue
    ts = os.path.join(vdir, f"{race}.ts")
    out = {"race": race, "key": pick["key"], "ogg": pick["path"], "duration": pick["duration"],
           "text": pick["text"], "txt": os.path.abspath(txt), "ts": os.path.abspath(ts) if os.path.exists(ts) else None}
    os.makedirs(os.path.join(out_root, race), exist_ok=True)
    json.dump(out, open(os.path.join(out_root, race, "line.json"), "w"), indent=1)
    print(f"{race:12s} {pick['key']:28s} {pick['duration']:6.2f}s  {' / '.join(pick['text'])[:70]}")
