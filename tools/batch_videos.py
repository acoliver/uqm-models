"""Resumable video queue: front grid -> (anim.json by the locator) -> scene -> frames -> mp4 -> review frames.

python tools/batch_videos.py <work_root> <race> [<race> ...]

Run from the toolchain directory (venv/, blender/). For each race in <work_root>/<race>/:
  1. front_grid.png from model.glb (input for the AI locator that writes anim.json),
  2. waits until anim.json exists (or uses a scene.json that names other races' models),
  3. video.json from line.json, plate.png, concept.json and the optional scene.json,
  4. comm_video.py -> video.blend, render frames to video_frames/, compose video.mp4
     with voice and subtitles (compose_video.py), delete the frames,
  5. review_frames.png: a strip of key frames (rest, mid-blink, loudest syllable, quiet).
Every step is skipped when its output exists. Create <work_root>/STOP_VIDEOS to stop.

scene.json (optional) lists instances for multi-creature scenes:
  {"instances": [{"race": "spathi", "pos": [x, depth, z], "width": 1.0, "yaw": 0, "speaker": true}],
   "camera": {...}}
"race" names the directory whose model.glb/anim.json to use (default: this race).
"""
import json
import os
import shutil
import subprocess
import sys
import time

root = None
TOOLS = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.path.abspath("blender/blender")
PY = os.path.abspath("venv/bin/python")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def run(race, step, cmd, timeout=None):
    logf = os.path.join(root, race, f"video_{step}.log")
    log(f"{race}: {step} ...")
    t = time.time()
    with open(logf, "w") as fh:
        try:
            rc = subprocess.call(["nice", "-n", "10"] + cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            rc = -9
    log(f"{race}: {step} exit {rc} in {time.time() - t:.0f}s")
    return rc == 0


def rpath(race, *p):
    return os.path.abspath(os.path.join(root, race, *p))


def model_of(race):
    for n in ("model.glb",):
        if os.path.exists(rpath(race, n)):
            return rpath(race, n)
    return None


def rebase_path(value, race):
    """Resolve archived absolute paths against the supplied work tree."""
    if not value:
        return value
    value = os.fspath(value)
    marker = "/races/"
    if marker in value:
        suffix = value.rsplit(marker, 1)[1]
        candidate = os.path.abspath(os.path.join(root, suffix))
    else:
        candidate = rpath(race, os.path.basename(value))
    return candidate


def rebase_line(line, race):
    for key in ("ogg", "txt", "ts"):
        if line.get(key):
            line[key] = rebase_path(line[key], race)
    return line


def rebase_video_spec(spec, race):
    for key in ("voice", "plate"):
        if spec.get(key):
            spec[key] = rebase_path(spec[key], race)
    for inst in spec.get("instances", []):
        for key in ("model", "anim", "props"):
            if inst.get(key):
                inst[key] = rebase_path(inst[key], race)
    return spec


def step_once(race):
    d = rpath(race)
    if os.path.exists(rpath(race, "VIDEO_FAILED")):
        return "done"
    if os.path.exists(rpath(race, "video.mp4")) and os.path.exists(rpath(race, "review_frames.png")):
        return "done"
    scene = json.load(open(rpath(race, "scene.json"))) if os.path.exists(rpath(race, "scene.json")) else None
    insts = scene["instances"] if scene else [{"race": race, "speaker": True}]
    for inst in insts:
        r = inst.get("race", race)
        if not model_of(r):
            return "wait"
        if not os.path.exists(rpath(r, "front_grid.png")):
            ok = run(race, "front_grid", [PY, os.path.join(TOOLS, "front_grid.py"), BLENDER, model_of(r),
                                          rpath(r, "front_grid.png")], timeout=900)
            return "ran" if ok else fail(race)
        if not os.path.exists(rpath(r, "anim.json")):
            return "wait"
    if not os.path.exists(rpath(race, "line.json")):
        return fail(race, "no voice line")
    line = rebase_line(json.load(open(rpath(race, "line.json"))), race)
    if not os.path.exists(rpath(race, "video.json")):
        conc = json.load(open(rpath(race, "concept.json"))) if os.path.exists(rpath(race, "concept.json")) else {}
        spec = {"race": race, "voice": line["ogg"], "plate": rpath(race, "plate.png"),
                "profile": conc.get("profile", "skin"), "camera": {"fill": 0.8, "lens": 35, "elev": 0.1},
                "instances": []}
        if scene and "camera" in scene:
            spec["camera"].update(scene["camera"])
        for k, inst in enumerate(insts):
            r = inst.get("race", race)
            spec["instances"].append({"model": model_of(r), "anim": rpath(r, "anim.json"),
                                      "pos": inst.get("pos", [0, 0, 0]), "width": inst.get("width", 1.0),
                                      "yaw": inst.get("yaw", 0), "speaker": inst.get("speaker", True),
                                      "seed": inst.get("seed", 7 + 13 * k),
                                      **{k_: inst[k_] for k_ in ("talk_window", "hat") if k_ in inst}})
            if os.path.exists(rpath(r, "props.glb")):  # furniture the character was posed against (couch, console)
                spec["instances"][-1]["props"] = rpath(r, "props.glb")
        json.dump(spec, open(rpath(race, "video.json"), "w"), indent=1)
        return "ran"
    if not os.path.exists(rpath(race, "video.blend")):
        video_spec_path = rpath(race, "video.json")
        runtime_spec_path = rpath(race, "video.runtime.json")
        spec = rebase_video_spec(json.load(open(video_spec_path)), race)
        with open(runtime_spec_path, "w") as stream:
            json.dump(spec, stream, indent=1)
        try:
            ok = run(race, "build", [BLENDER, "-b", "-P", os.path.join(TOOLS, "comm_video.py"), "--",
                                     runtime_spec_path, rpath(race, "video.blend")], timeout=1800)
        finally:
            os.remove(runtime_spec_path)
        return "ran" if ok else fail(race)
    frames = rpath(race, "video_frames")
    mp4 = rpath(race, "video.mp4")
    if os.path.exists(mp4) and os.path.getmtime(mp4) < os.path.getmtime(rpath(race, "video.blend")):
        # a render that was still running when the scene was reset finished afterwards; drop it
        log(f"{race}: video.mp4 is older than video.blend, rendering again")
        os.remove(mp4)
        shutil.rmtree(frames, ignore_errors=True)
        for f in ("review_frames.png", "review_frames.png.look.jpg"):
            if os.path.exists(rpath(race, f)):
                os.remove(rpath(race, f))
    if not os.path.exists(mp4):
        os.makedirs(frames, exist_ok=True)
        ok = run(race, "render", [BLENDER, "-b", rpath(race, "video.blend"), "-o", frames + "/f####", "-F", "PNG",
                                  "-x", "1", "-a"])
        if not ok:
            return fail(race)
        ok = run(race, "compose", [BLENDER, "-b", "-P", os.path.join(TOOLS, "compose_video.py"), "--", frames,
                                   line["ogg"], line["txt"], line["ts"] or "-", line["key"],
                                   rpath(race, "video.mp4")], timeout=3600)
        return "ran" if ok else fail(race)
    ok = run(race, "review", [PY, os.path.join(TOOLS, "review_frames.py"), rpath(race, "video.blend"),
                              frames, line["ogg"], rpath(race, "review_frames.png")], timeout=600)
    if ok:
        shutil.rmtree(frames, ignore_errors=True)
    return "ran" if ok else fail(race)


def fail(race, why="see video_*.log"):
    open(rpath(race, "VIDEO_FAILED"), "w").write(why + "\n")
    log(f"{race}: VIDEO FAILED ({why})")
    return "failed"


def main():
    global root
    root, races = sys.argv[1], sys.argv[2:]
    while not os.path.exists(os.path.join(root, "STOP_VIDEOS")):
        states = {}
        for r in races:
            states[r] = step_once(r)
            if states[r] in ("ran", "failed"):
                break
        else:
            if all(s == "done" for s in states.values()):
                log("all videos done")
                break
            log(f"waiting: {' '.join(r for r, s in states.items() if s == 'wait')}")
            time.sleep(120)


if __name__ == "__main__":
    main()
