"""Collect finished characters into an explicit external gallery directory.

python tools/build_gallery.py <work_root> --gallery-dir <external_gallery_directory>

For every character directory in <work_root> that has a contact sheet or a
video, copies into <external_gallery_directory>/characters/<name>/:
  model.glb (opaque textures as JPEG), contact_sheet.jpg, video.mp4, review_frames.jpg, anim.json, scene.json,
  game_anims.json, line.json (voice line used), concept/hero.jpg, concept/turnaround*.jpg,
  concept/plate.jpg, concept.json, reviews/review_*.json, human.json (humans)
Large PNGs are stored as quality-90 JPEGs to keep the Git LFS footprint down.
Then writes characters/README.md (a table for GitHub) and characters/index.html (a local
page that plays every video inline next to its contact sheet).
"""
import argparse
import glob
import html
import json
import os
import shutil
import subprocess
import sys

from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("work_root", help="directory containing per-character work")
parser.add_argument("--gallery-dir", required=True,
                    help="explicit external directory for generated gallery files")
args = parser.parse_args()
work = os.path.abspath(args.work_root)
gallery_dir = os.path.realpath(args.gallery_dir)
model_root = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.commonpath((model_root, gallery_dir)) == model_root:
    parser.error("--gallery-dir must be outside the uqm-models tree")
out_root = os.path.join(gallery_dir, "characters")
os.makedirs(out_root, exist_ok=True)

NAMES = {
    "arilou": "Arilou Lalee'lay", "chmmr": "Chmmr", "commander": "Starbase Commander Hayes", "druuge": "Druuge",
    "ilwrath": "Ilwrath", "kohrah": "Ur-Quan Kohr-Ah", "melnorme": "Melnorme", "mycon": "Mycon", "orz": "Orz",
    "pkunk": "Pkunk", "probe": "Slylandro Probe", "safeones": "The Safe Ones (Spathi High Council)",
    "shofixti": "Shofixti", "slylandro": "Slylandro", "spathi": "Spathi", "supox": "Supox", "syreen": "Syreen",
    "thraddash": "Thraddash", "umgah": "Umgah", "utwig": "Utwig", "vux": "VUX", "yehat": "Yehat",
    "zoqfotpik": "Zoq-Fot-Pik",
}


def jpg(src, dst, max_side=None):
    im = Image.open(src).convert("RGB")
    if max_side:
        im.thumbnail((max_side, max_side))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    im.save(dst, quality=90)


def slim(src, dst):
    """Copy a model with its opaque textures re-encoded as JPEG (tools/slim_glb.py)."""
    if os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "slim_glb.py"), src, dst], check=True)


def copy(src, dst):
    if os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


rows = []
for name in sorted(NAMES):
    d = os.path.join(work, name)
    if not os.path.isdir(d):
        continue
    has_sheet = os.path.exists(os.path.join(d, "contact_sheet.png"))
    has_video = os.path.exists(os.path.join(d, "video.mp4"))
    if not (has_sheet or has_video):
        continue
    o = os.path.join(out_root, name)
    os.makedirs(o, exist_ok=True)
    slim(os.path.join(d, "model.glb"), os.path.join(o, "model.glb"))
    for part in ("zoq", "fot", "pik"):  # Zoq-Fot-Pik is three models
        p = os.path.join(d, part)
        if os.path.isdir(p):
            slim(os.path.join(p, "model.glb"), os.path.join(o, part, "model.glb"))
            copy(os.path.join(p, "anim.json"), os.path.join(o, part, "anim.json"))
            if os.path.exists(os.path.join(p, "contact_sheet.png")):
                jpg(os.path.join(p, "contact_sheet.png"), os.path.join(o, part, "contact_sheet.jpg"))
    if has_sheet:
        jpg(os.path.join(d, "contact_sheet.png"), os.path.join(o, "contact_sheet.jpg"))
    copy(os.path.join(d, "video.mp4"), os.path.join(o, "video.mp4"))
    if os.path.exists(os.path.join(d, "review_frames.png")):
        jpg(os.path.join(d, "review_frames.png"), os.path.join(o, "review_frames.jpg"))
    for f in ("anim.json", "scene.json", "game_anims.json", "line.json", "concept.json", "human.json"):
        copy(os.path.join(d, f), os.path.join(o, f))
    for f in ("hero.png", "plate.png") + tuple(os.path.basename(x) for x in glob.glob(os.path.join(d, "turnaround*.png"))):
        if os.path.exists(os.path.join(d, f)):
            jpg(os.path.join(d, f), os.path.join(o, "concept", f.replace(".png", ".jpg")), 2048)
    revs = sorted(glob.glob(os.path.join(d, "review_*.json")))
    for r in revs:
        copy(r, os.path.join(o, "reviews", os.path.basename(r)))
    scores = {}
    for r in revs:
        try:
            j = json.load(open(r))
            scores[os.path.basename(r)[7:-5]] = (j.get("score"), j.get("verdict"))
        except ValueError:
            pass
    line = json.load(open(os.path.join(d, "line.json"))) if os.path.exists(os.path.join(d, "line.json")) else {}
    sheet_img = ("contact_sheet.jpg" if has_sheet else
                 "review_frames.jpg" if os.path.exists(os.path.join(o, "review_frames.jpg")) else None)
    rows.append(dict(name=name, title=NAMES[name], sheet=sheet_img, video=has_video, scores=scores,
                     line=" ".join(line.get("text", []))[:160], model=os.path.exists(os.path.join(o, "model.glb"))))


def score_txt(sc, kind):
    keys = sorted(k for k in sc if k.startswith(kind))
    return ", ".join(f"r{k[-1]} {sc[k][0]}/5" for k in keys) or "not reviewed"


md = ["# Character gallery", "",
      "Photoreal 3D remasters of the Star Control II comm-screen characters, each with a contact sheet "
      "(original sprite, concept, turnaround, model renders, what the game animates), a short voiced comm "
      "video, and the AI review results. Scores are out of 5; `model` reviews judge the 3D model against the "
      "original art, `video` reviews judge key frames of the animation. Open `index.html` locally to play every "
      "video in one page.", "",
      "| Character | Contact sheet | Video | Model reviews | Video reviews |", "|---|---|---|---|---|"]
for r in rows:
    sheet = f"[![{r['title']}]({r['name']}/{r['sheet']})]({r['name']}/{r['sheet']})" if r["sheet"] else ""
    vid = f"[video.mp4]({r['name']}/video.mp4)" if r["video"] else "pending"
    md.append(f"| **{r['title']}** | {sheet} | {vid} | {score_txt(r['scores'], 'model')} | "
              f"{score_txt(r['scores'], 'video')} |")
open(os.path.join(out_root, "README.md"), "w").write("\n".join(md) + "\n")

cards = []
for r in rows:
    vid = (f'<video controls preload="metadata" src="{r["name"]}/video.mp4"></video>' if r["video"]
           else "<p>video pending</p>")
    sheet = f'<a href="{r["name"]}/{r["sheet"]}"><img src="{r["name"]}/{r["sheet"]}"></a>' if r["sheet"] else ""
    cards.append(f"""<section><h2>{html.escape(r['title'])}</h2>
<p class="meta">model: {score_txt(r['scores'], 'model')} &middot; video: {score_txt(r['scores'], 'video')}
{' &middot; <a href="' + r['name'] + '/model.glb">model.glb</a>' if r['model'] else ''}</p>
<div class="row">{vid}{sheet}</div><p class="line">&ldquo;{html.escape(r['line'])}&rdquo;</p></section>""")
page = f"""<!doctype html><meta charset="utf-8"><title>UQM 3D remaster gallery</title>
<style>body{{background:#16161a;color:#ddd;font-family:sans-serif;margin:24px}}h1{{color:#ffd77a}}
section{{margin:0 0 36px}}h2{{color:#ffd77a;margin:0 0 4px}}.meta{{color:#aaa;margin:0 0 8px}}a{{color:#8cf}}
.row{{display:flex;gap:12px;align-items:flex-start}}video{{width:640px;max-width:48vw}}
.row img{{max-width:48vw;max-height:360px}}.line{{color:#bbb;font-style:italic}}</style>
<h1>UQM 3D remaster gallery</h1>
<p>{len(rows)} characters. Click a contact sheet for full size.</p>
{''.join(cards)}"""
open(os.path.join(out_root, "index.html"), "w").write(page)
print(f"gallery: {len(rows)} characters -> {out_root}")
