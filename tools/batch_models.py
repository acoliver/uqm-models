"""Resumable model queue: views -> shape -> texture -> roughness -> previews, per race.

python tools/batch_models.py <work_root> <race> [<race> ...]

Run from the toolchain directory (the one holding venv/, blender/, hy3d/, models/,
hf/ and u2net/). Each race lives in <work_root>/<race>/ and is ready for 3D once
views/front.png, left.png, back.png and right.png exist (see split_turnaround.py).
Every step writes its own output and log next to them and is skipped when its
output already exists, so the queue can be stopped and restarted at any time.
An optional <race>/race.json can set {"profile": "wet|skin|fur|hard",
"octree": 320}. Races without views yet are revisited until they have them.
Create <work_root>/STOP to end the queue after the current step.
"""
import json
import os
import subprocess
import sys
import time

root, races = sys.argv[1], sys.argv[2:]
TOOLS = os.path.dirname(os.path.abspath(__file__))
ENV = dict(os.environ, HY3DGEN_MODELS=os.path.abspath("models"), HF_HOME=os.path.abspath("hf"),
           U2NET_HOME=os.path.abspath("u2net"))


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def run(race, step, cmd):
    d = os.path.join(root, race)
    logf = os.path.join(d, f"{step}.log")
    log(f"{race}: {step} ...")
    t = time.time()
    with open(logf, "w") as fh:
        rc = subprocess.call(["nice", "-n", "10"] + cmd, stdout=fh, stderr=subprocess.STDOUT, env=ENV)
    log(f"{race}: {step} exit {rc} in {time.time() - t:.0f}s")
    return rc == 0


def concept_files(race):
    """(turnaround, concept.json) for race; a part such as zoqfotpik/zoq uses the parent's turnaround_zoq.png."""
    d = os.path.join(root, race)
    parent, part = os.path.dirname(d), os.path.basename(d)
    for t, c in ((os.path.join(d, "turnaround.png"), os.path.join(d, "concept.json")),
                 (os.path.join(parent, f"turnaround_{part}.png"), os.path.join(parent, "concept.json"))):
        if os.path.exists(t):
            return t, c
    return None, os.path.join(d, "concept.json")


def cfg(race):
    c = {}
    for p in (concept_files(race)[1], os.path.join(root, race, "race.json")):
        if os.path.exists(p):
            try:
                c.update(json.load(open(p)))
            except ValueError:
                pass
    return c


def step_once(race, allow_shape=True):
    """Run the next missing step for race. Returns 'done', 'wait', 'ran' or 'failed'.
    With allow_shape False the hour-long shape step is skipped (returns 'wait') so that quick
    texture and preview steps of other races are not held up behind it."""
    d = os.path.join(root, race)
    if os.path.exists(os.path.join(d, "FAILED")):
        return "done"
    c = cfg(race)
    views = os.path.join(d, "views")
    if not all(os.path.exists(os.path.join(views, v + ".png")) for v in ("front", "left", "back", "right")):
        turn, conc = concept_files(race)
        # concept.json is written after the turnaround has been checked, so its presence means "final"
        if not (turn and os.path.exists(conc)):
            return "wait"
        os.makedirs(d, exist_ok=True)
        ok = run(race, "split", ["venv/bin/python", "-u", os.path.join(TOOLS, "split_turnaround.py"), turn, views, "1024"])
        if not ok:
            open(os.path.join(d, "FAILED"), "w").write("split failed\n")
            return "failed"
        return "ran"
    mv, tex, fin = (os.path.join(d, n) for n in ("mv.glb", "textured.glb", "model.glb"))
    if not os.path.exists(mv):
        if not allow_shape:
            return "wait"
        ok = run(race, "shape", ["venv/bin/python", "-u", "gen_shape_mv.py", views, mv, "5", str(c.get("octree", 320))])
    elif not os.path.exists(tex):
        ok = run(race, "texture", ["venv/bin/python", "-u", os.path.join(TOOLS, "project_texture_mv.py"),
                                   mv, os.path.join(d, "mv"), tex, "2048"])
    elif not os.path.exists(fin):
        eyes = os.path.join(d, "eyes.json")
        ok = run(race, "roughness", ["venv/bin/python", "-u", os.path.join(TOOLS, "remaster_roughness.py"), tex,
                                     eyes if os.path.exists(eyes) else "-", "eyes", c.get("profile", "skin"), fin])
    elif not os.path.exists(os.path.join(d, "previews", "tex_325.png")):
        os.makedirs(os.path.join(d, "previews"), exist_ok=True)
        ok = run(race, "previews_clay", ["blender/blender", "-b", "-P", os.path.join(TOOLS, "render_views.py"), "--",
                                         mv, os.path.join(d, "previews", "x"), "clay", "35", "768", "24", "studio"])
        ok = ok and run(race, "previews", ["blender/blender", "-b", "-P", os.path.join(TOOLS, "render_views.py"), "--",
                                           fin, os.path.join(d, "previews", "x"), "tex", "0,35,90,180,325", "768", "32",
                                           "studio"])
        if ok:  # render_views names files <prefix>_<mode>_<yaw>.png; keep short names
            for f in os.listdir(os.path.join(d, "previews")):
                if f.startswith("x_"):
                    os.replace(os.path.join(d, "previews", f), os.path.join(d, "previews", f[2:]))
    else:
        return "done"
    if not ok:
        open(os.path.join(d, "FAILED"), "w").write("see logs\n")
        log(f"{race}: FAILED, marked and skipped")
        return "failed"
    return "ran"


while not os.path.exists(os.path.join(root, "STOP")):
    states = {}
    for allow_shape in (False, True):  # quick steps for every race first, then one shape
        for r in races:
            states[r] = step_once(r, allow_shape)
            if states[r] in ("ran", "failed"):
                break  # restart from the top so earlier races finish first
        else:
            continue
        break
    else:
        if all(s == "done" for s in states.values()):
            log("all races done")
            break
        waiting = [r for r, s in states.items() if s == "wait"]
        log(f"waiting for views: {' '.join(waiting)}")
        time.sleep(90)
