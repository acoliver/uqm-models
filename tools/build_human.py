"""Build a lifelike 3D human with MPFB2 (MakeHuman for Blender), headless.

    export BLENDER_USER_RESOURCES=<repo>/tmp/3d/blender_user
    blender -b --python-exit-code 1 -P tools/build_human.py -- <human.json> <out_dir> [--no-render]

human.json fields: sex, age_years, height_cm, build, skin, hair{style,colour}, eyes,
face_notes, clothing, pose, framing.  Every field is optional and free text is
interpreted by keyword, so the description can stay in plain words.

Outputs in <out_dir>:
    human.blend          rigged, posed, textured human (Cycles materials, SSS skin)
    model.glb            posed static meshes with materials and face morph targets
    previews/            tex_000/035/325/090.png, headshot.png, blink.png, mouth_open.png

Face shape keys (value 0): ARKit face units (eyeBlinkLeft ... tongueOut), the 22 MPFB
visemes (sil_00, aa_ah_ax_01, ...) and combined keys blink, mouth_open, smile.  They exist on
the body, eyebrows, eyelashes and (jaw motion only) on teeth and tongue, so the glb morphs
keep the accessories attached to the face.
"""
import colorsys
import glob
import json
import math
import os
import re
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pose_check  # noqa: E402  interpenetration and contact test
import pose_rig  # noqa: E402  IK, joint limits, hand placement

T0 = time.time()


def log(*a):
    print("[build_human %5.1fs]" % (time.time() - T0), *a, flush=True)


try:
    from bl_ext.blender_org.mpfb.entities.clothes.mhclo import Mhclo
    from bl_ext.blender_org.mpfb.services.assetservice import AssetService
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.targetservice import TargetService
except ImportError:  # extension not auto-enabled: BLENDER_USER_RESOURCES missing or prefs absent
    import addon_utils

    addon_utils.enable("bl_ext.blender_org.mpfb", default_set=False)
    from bl_ext.blender_org.mpfb.entities.clothes.mhclo import Mhclo
    from bl_ext.blender_org.mpfb.services.assetservice import AssetService
    from bl_ext.blender_org.mpfb.services.humanservice import HumanService
    from bl_ext.blender_org.mpfb.services.targetservice import TargetService

# --------------------------------------------------------------------------------------
# Description parsing
# --------------------------------------------------------------------------------------

COLOURS = {  # sRGB, used for hair, eyes, clothes and skin tint
    "black": (0.04, 0.04, 0.045), "charcoal": (0.16, 0.17, 0.19), "white": (0.93, 0.93, 0.92),
    "silver": (0.72, 0.74, 0.77), "grey": (0.5, 0.51, 0.53), "gray": (0.5, 0.51, 0.53),
    "slate": (0.33, 0.38, 0.45), "brown": (0.33, 0.19, 0.1), "chestnut": (0.3, 0.15, 0.08),
    "auburn": (0.36, 0.1, 0.06), "mahogany": (0.26, 0.07, 0.05), "burgundy": (0.35, 0.04, 0.09),
    "maroon": (0.3, 0.04, 0.08), "red": (0.62, 0.07, 0.06), "crimson": (0.55, 0.04, 0.09),
    "copper": (0.58, 0.28, 0.14), "ginger": (0.62, 0.28, 0.1), "orange": (0.9, 0.42, 0.08),
    "blonde": (0.78, 0.62, 0.33), "blond": (0.78, 0.62, 0.33), "golden": (0.85, 0.65, 0.15),
    "gold": (0.85, 0.65, 0.15), "yellow": (0.9, 0.8, 0.15), "tan": (0.7, 0.52, 0.35),
    "olive": (0.42, 0.42, 0.2), "green": (0.1, 0.5, 0.2), "emerald": (0.05, 0.55, 0.3),
    "teal": (0.1, 0.5, 0.5), "cyan": (0.2, 0.7, 0.8), "blue": (0.15, 0.3, 0.75), "steelblue": (0.33, 0.44, 0.55),
    "navy": (0.05, 0.08, 0.3), "periwinkle": (0.5, 0.55, 0.85), "azure": (0.3, 0.55, 0.85),
    "violet": (0.5, 0.2, 0.7), "purple": (0.33, 0.12, 0.5), "lavender": (0.7, 0.6, 0.85),
    "indigo": (0.2, 0.1, 0.5), "magenta": (0.8, 0.1, 0.55), "pink": (0.9, 0.5, 0.65),
    "bronze": (0.55, 0.35, 0.15), "beige": (0.8, 0.7, 0.55), "cream": (0.95, 0.9, 0.75),
    "ivory": (0.95, 0.92, 0.82), "reddish": (0.45, 0.12, 0.08),
}
DARK_WORDS, LIGHT_WORDS = {"dark", "deep", "rich"}, {"light", "pale", "soft", "pastel"}
HUE_SKIN_WORDS = {"blue", "grey", "gray", "green", "purple", "violet", "pink", "red", "orange", "yellow",
                  "periwinkle", "lavender", "teal", "cyan", "azure", "silver", "indigo", "magenta"}

EYE_MATERIALS = {  # MPFB eye material -> representative sRGB
    "blue": (0.25, 0.4, 0.78), "bluegreen": (0.2, 0.55, 0.6), "brown": (0.3, 0.17, 0.08),
    "brownlight": (0.5, 0.3, 0.12), "deepblue": (0.1, 0.15, 0.5), "green": (0.2, 0.55, 0.2),
    "grey": (0.5, 0.52, 0.55), "ice": (0.7, 0.85, 0.95), "lightblue": (0.5, 0.7, 0.9),
}


def flat(x):
    if x is None:
        return ""
    if isinstance(x, dict):
        return " ".join(flat(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return " ".join(flat(v) for v in x)
    return str(x)


def lerp3(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def parse_colour(text):
    """sRGB triple for a phrase such as 'dark chestnut brown', 'blue-grey' or '#7a8fb0'; None if no colour."""
    text = flat(text).lower()
    m = re.search(r"#([0-9a-f]{6})", text)
    if m:
        h = m.group(1)
        return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    found, dark, light = [], False, False
    for w in re.findall(r"[a-z]+", text):
        if w in DARK_WORDS:
            dark = True
        elif w in LIGHT_WORDS:
            light = True
        elif w in COLOURS:
            found.append(COLOURS[w])
    if not found:
        return None
    c = tuple(sum(f[i] for f in found) / len(found) for i in range(3))
    if dark:
        c = tuple(v * 0.55 for v in c)
    if light:
        c = lerp3(c, (1, 1, 1), 0.4)
    return c


def colour_near(text, keywords, window=4):
    """Colour mentioned within `window` words before or after any keyword (None if none)."""
    words = re.findall(r"[a-z#0-9]+", flat(text).lower())
    for i, w in enumerate(words):
        if any(w.startswith(k) for k in keywords):
            for span in (words[max(0, i - window):i][::-1], words[i + 1:i + 1 + window]):
                for j, cand in enumerate(span):
                    if cand in COLOURS:
                        # take adjacent modifiers too ("dark grey")
                        pre = " ".join(span[max(0, j - 1):j + 1]) if span is words[i + 1:i + 1 + window] else " ".join(span[j:j + 2][::-1])
                        return parse_colour(pre) or COLOURS[cand]
    return None


def has(text, *keys):
    t = flat(text).lower()
    return any(k in t for k in keys)


def srgb_to_linear(c):
    return tuple((v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for v in c)


class Description:
    def __init__(self, d):
        self.raw = d
        self.sex = flat(d.get("sex", "male")).lower()
        self.female = any(k in self.sex for k in ("female", "woman", "girl")) and "male" not in self.sex.replace("female", "")
        if self.sex.strip() in ("f", "female"):
            self.female = True
        self.androgynous = has(self.sex, "andro", "neutral", "other")
        try:
            self.age = float(d.get("age_years", 35))
        except (TypeError, ValueError):
            self.age = 35.0
        try:
            self.height_cm = float(d.get("height_cm", 175))
        except (TypeError, ValueError):
            self.height_cm = 175.0
        self.build = flat(d.get("build"))
        self.skin = flat(d.get("skin"))
        hair = d.get("hair", {})
        if isinstance(hair, dict):
            self.hair_style, self.hair_colour_text = flat(hair.get("style")), flat(hair.get("colour", hair.get("color")))
        else:
            self.hair_style, self.hair_colour_text = flat(hair), flat(hair)
        self.eyes = flat(d.get("eyes"))
        self.face = flat(d.get("face_notes"))
        self.clothing = flat(d.get("clothing"))
        # explicit MPFB macro values (muscle, weight, proportions) override the ones read from "build"
        self.macros = d.get("macros") or {}
        # crossed-arm pose: forearm height below the shoulders and wrist reach past the midline (metres)
        self.fold = d.get("fold") or {}
        # explicit MakeHuman detail target weights, applied after (and replacing) the ones read from the text
        self.details = d.get("details") or {}
        self.base_dir = "."
        # build without the shirt (trousers, belt and shoes stay) to judge and sculpt the torso anatomy itself
        self.shirtless = bool(d.get("shirtless", False))
        self.pose = flat(d.get("pose"))
        # a skin texture with the face repainted from a photoreal image (tools/face_paint.py), relative to human.json
        self.face_texture = d.get("face_texture")
        # per-part scale factors measured from reference images (tools/fit_body.py), relative to human.json
        self.body_fit = d.get("body_fit")
        self.hair_strands = d.get("hair_strands")
        # false: no painted lips, lids or blush (a base for face_paint, where the photo supplies them)
        self.makeup = d.get("makeup", True)  # strand hair spec (tools/hair_strands.py), replaces the shell
        # face keys baked into the resting face, e.g. {"mouthSmileLeft": 0.12, ...}: the neutral MakeHuman face reads
        # as cold or menacing (wide eyes, slack downturned mouth); a trace of smile and squint reads as kind
        self.rest_expression = d.get("rest_expression") or {}
        self.framing = flat(d.get("framing"))


# --------------------------------------------------------------------------------------
# Macro phenotype
# --------------------------------------------------------------------------------------

def age_to_macro(years):
    """MPFB age slider: 0=1y, 0.1875=11y, 0.5=25y, 1.0=90y."""
    pts = [(1, 0.0), (11, 0.1875), (25, 0.5), (90, 1.0)]
    years = max(1.0, min(90.0, years))
    for (y0, m0), (y1, m1) in zip(pts, pts[1:]):
        if years <= y1:
            return m0 + (m1 - m0) * (years - y0) / (y1 - y0)
    return 1.0


def phenotype(desc, height_macro=0.5):
    b = desc.build.lower()
    muscle, weight, props = 0.5, 0.5, 0.5
    if has(b, "muscular", "muscle", "brawny", "powerful", "ripped", "bodybuild", "burly"):
        muscle = 0.85
    if has(b, "very muscular", "hulking", "massively", "bodybuild"):
        muscle = 0.95
    if has(b, "muscular", "powerful", "burly") and not desc.female:
        # fit, not a bodybuilder: muscle 1.0 with proportions 0.72 gave the cartoon "Incredibles" Commander;
        # MPFB looks natural with proportions at 0.5 and muscle around 0.5-0.6 (research/humanoid_posing.md)
        # the liked concept is lean and visibly strong: more muscle, less weight (weight is what made the chest soft)
        muscle, props = 0.92, 0.5
    elif has(b, "athletic", "toned", "fit"):
        muscle = max(muscle, 0.68)
    if has(b, "slim", "slender", "lithe", "willowy", "lean", "svelte", "thin", "delicate", "petite"):
        weight, muscle = 0.32, min(muscle, 0.4)
    if has(b, "stocky", "heavy", "stout", "heavyset", "plump", "curvy", "voluptuous"):
        weight = 0.62
    if has(b, "broad", "barrel"):
        weight = max(weight, 0.52)
    muscle = min(muscle, 0.92)  # slider extremes are what make MPFB bodies look cartoonish
    if muscle >= 0.6 and not desc.female:
        weight = 0.42  # lean: higher weight gave the Commander a soft chest that read as breasts
    if has(b, "graceful", "elegant", "statuesque", "ideal", "beautiful", "hourglass", "idealized"):
        props = 0.6
    muscle = desc.macros.get("muscle", muscle)
    weight = desc.macros.get("weight", weight)
    props = desc.macros.get("proportions", props)
    skin_txt = desc.skin.lower()
    race = {"asian": 0.0, "caucasian": 1.0, "african": 0.0}
    if has(skin_txt, "african", "black"):
        race = {"asian": 0.0, "caucasian": 0.0, "african": 1.0}
    elif re.search(r"\basian\b", skin_txt):
        race = {"asian": 1.0, "caucasian": 0.0, "african": 0.0}
    mac = TargetService.get_default_macro_info_dict()
    mac.update(
        gender=0.5 if desc.androgynous else (0.0 if desc.female else 1.0),
        age=age_to_macro(desc.age), muscle=muscle, weight=weight, proportions=props,
        height=height_macro, cupsize=0.6 if desc.female else 0.5, firmness=0.6, race=race)
    return mac


def create_human_with_height(desc):
    """Secant search on the height macro so the mesh height matches height_cm (+-1 cm)."""
    target = desc.height_cm / 100.0

    def measure(h):
        bm = HumanService.create_human(macro_detail_dict=phenotype(desc, h))
        z = bm.dimensions.z
        bpy.data.objects.remove(bm, do_unlink=True)
        return z

    h0, h1 = 0.5, 0.75 if target > 1.74 else 0.25
    z0, z1 = measure(h0), measure(h1)
    for _ in range(4):
        if abs(z1 - z0) < 1e-6:
            break
        h2 = max(0.0, min(1.0, h1 + (target - z1) * (h1 - h0) / (z1 - z0)))
        h0, z0 = h1, z1
        h1, z1 = h2, measure(h2)
        if abs(z1 - target) < 0.008:
            break
    log("height macro %.3f -> %.3f m (wanted %.3f)" % (h1, z1, target))
    basemesh = HumanService.create_human(macro_detail_dict=phenotype(desc, h1))
    apply_detail_targets(desc, basemesh)
    return basemesh, h1


def detail_targets(desc):
    """(target name, weight) pairs refining the macro phenotype from build and face notes."""
    b, f = desc.build.lower(), desc.face.lower()
    both = b + " " + f
    out = []

    def add(names, w):
        for n in names.split():
            out[:] = [t for t in out if t[0] != n] + [(n, max([w] + [t[1] for t in out if t[0] == n]))]

    if has(b, "muscular", "muscle", "brawny", "powerful", "ripped", "bodybuild", "burly") and not desc.female:
        add("torso-vshape-incr", 0.3)
        add("torso-muscle-pectoral-incr", 0.2)
        # flat, square male chest: no rounded lower pec edge for the tight shirt to drape into
        add("breast-point-decr", 0.6)
        add("breast-volume-vert-up", 0.4)
        add("measure-bust-circ-decr", 0.25)
        add("torso-muscle-dorsi-incr", 0.3)
        add("l-upperarm-muscle-incr r-upperarm-muscle-incr", 0.8)
        add("l-upperarm-shoulder-muscle-incr r-upperarm-shoulder-muscle-incr", 0.35)
        add("l-lowerarm-muscle-incr r-lowerarm-muscle-incr", 0.65)
        add("torso-scale-horiz-incr", 0.15)
        add("measure-shoulder-dist-incr", 0.2)
        add("l-upperarm-scale-horiz-incr r-upperarm-scale-horiz-incr", 0.1)
        add("l-upperarm-fat-decr r-upperarm-fat-decr", 0.5)
        # the liked concept's face: long and lean, high cheekbones, deep-set eyes under a low brow, square jaw
        add("head-scale-vert-incr", 0.3)
        add("l-cheek-bones-incr r-cheek-bones-incr", 0.5)
        add("eyebrows-trans-down", 0.35)
        add("eyebrows-trans-forward", 0.3)
        add("l-eye-bag-decr r-eye-bag-decr", 0.4)
        add("head-age-incr", 0.2)
        # leaner, squarer face: less cheek and chin fat, firmer jaw
        add("head-fat-decr", 0.6)
        add("l-cheek-volume-decr r-cheek-volume-decr", 0.7)
        add("neck-double-decr", 0.8)
        add("head-rectangular", 0.35)
        add("chin-prominent-incr", 0.4)
        add("chin-prognathism-incr", 0.15)
    if has(both, "broad shoulder", "broad-shoulder"):
        add("torso-scale-horiz-incr measure-shoulder-dist-incr", 0.35)
    # open the lids so the eyeballs show iris and sclera instead of a narrow dark slit
    # 0.7 here left white showing above the iris: the Commander read as a staring maniac. A relaxed, trustworthy
    # face has the upper lid just touching or slightly covering the top of the iris.
    add("l-eye-height1-incr r-eye-height1-incr l-eye-height2-incr r-eye-height2-incr", 0.15)
    if has(both, "thick neck", "bull neck"):
        add("neck-scale-horiz-incr", 0.35)
    if has(both, "square"):
        add("head-square", 0.6)
        add("chin-width-incr chin-bones-incr", 0.6)
    if has(both, "firm jaw", "strong jaw", "square jaw", "square firm"):
        add("chin-prominent-incr chin-jaw-drop-decr", 0.3)
    if has(both, "strong brow", "heavy brow"):
        add("forehead-nubian-incr", 0.35)
    if has(both, "laugh line"):
        add("mouth-laugh-lines-in", 0.5)
    if has(both, "cheekbone", "cheek bone"):
        # moderate: at 0.85 with hollowed cheeks the Syreen read as a gaunt, masculine face
        add("l-cheek-bones-incr r-cheek-bones-incr", 0.45 if desc.female else 0.6)
        add("l-cheek-volume-decr r-cheek-volume-decr", 0.1 if desc.female else 0.3)
    if desc.female:
        # clearly feminine features: softer oval head and jaw, smaller nose, fuller lips, larger eyes, slimmer neck
        add("head-oval", 0.45)
        add("chin-width-decr", 0.35)
        add("chin-prominent-decr chin-bones-decr", 0.25)
        add("nose-scale-horiz-decr nose-volume-decr", 0.3)
        add("nose-point-up", 0.2)
        add("mouth-lowerlip-volume-incr mouth-upperlip-volume-incr", 0.4)
        add("mouth-cupidsbow-incr", 0.3)
        add("l-eye-scale-incr r-eye-scale-incr", 0.25)
        add("forehead-nubian-decr", 0.25)
        add("neck-scale-horiz-decr measure-neck-circ-decr", 0.35)
        if has(desc.build.lower(), "slim", "slender", "lithe", "willowy", "svelte", "petite"):
            # MPFB's female base carries heavy hips and thighs even at weight 0.32 (the Syreen read as wide-hipped
            # and short-legged); slim narrows the pelvis and thighs and lengthens the legs a little
            add("hip-scale-horiz-decr", 0.35)
            add("hip-scale-depth-decr", 0.2)
            add("l-upperleg-fat-decr r-upperleg-fat-decr", 0.5)
            add("l-upperleg-scale-horiz-decr r-upperleg-scale-horiz-decr", 0.25)
            add("measure-thigh-circ-decr", 0.3)
            add("stomach-pregnant-decr", 0.3)
            add("upperlegs-height-incr lowerlegs-height-incr", 0.2)
    if has(both, "narrow chin", "pointed chin"):
        add("chin-width-decr", 0.7)
        add("chin-triangle", 0.5)
    if has(both, "full lips", "glossy lips", "rouged", "red lips"):
        add("mouth-lowerlip-volume-incr mouth-upperlip-volume-incr", 0.3)
    if has(both, "half smile", "knowing"):
        add("mouth-angles-up", 0.3)
    if desc.age > 36:
        add("head-age-incr", min(0.7, (desc.age - 30) / 20.0))
    for n, w in desc.details.items():
        out[:] = [t for t in out if t[0] != n] + ([(n, float(w))] if w else [])
    return out


def apply_detail_targets(desc, basemesh):
    for name, w in detail_targets(desc):
        path = TargetService.target_full_path(name)
        if not path:
            log("WARNING: detail target not found:", name)
            continue
        # "$md" prefix: the exporter and bake step treat these as part of the body, not as animation keys
        TargetService.load_target(basemesh, path, weight=w, name="$md-detail-" + name)
    log("detail targets:", ", ".join("%s=%.2f" % t for t in detail_targets(desc)))


# --------------------------------------------------------------------------------------
# Images and materials
# --------------------------------------------------------------------------------------

def load_image(path, colorspace="sRGB"):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def tint_image(src, target_srgb, mix=0.9, name="tinted", contrast=1.0, gain=1.0, max_ratio=4.0):
    """Recolour `src` so its mean tone becomes target_srgb while keeping luminance detail (alpha kept)."""
    w, h = src.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    src.pixels.foreach_get(buf)
    px = buf.reshape(-1, 4)
    lum = px[:, 0] * 0.299 + px[:, 1] * 0.587 + px[:, 2] * 0.114
    sel = px[:, 3] > 0.5
    avg = float(lum[sel].mean()) if sel.any() else 0.5
    ratio = np.clip(lum / max(avg, 1e-4), 0, max_ratio) ** contrast
    tgt = np.array(target_srgb, dtype=np.float32)
    out = np.clip(ratio[:, None] * tgt[None, :] * gain, 0, 1)
    px[:, :3] = px[:, :3] * (1 - mix) + out * mix
    img = bpy.data.images.new(name, w, h, alpha=True)
    img.colorspace_settings.name = "sRGB"
    img.pixels.foreach_set(buf)
    img.pack()
    return img


def principled_material(name, colour=(0.8, 0.8, 0.8), image=None, normal=None, roughness=0.6, metallic=0.0,
                        alpha=False, normal_strength=0.8, specular=0.4, emission=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = specular
    bsdf.inputs["Base Color"].default_value = (*srgb_to_linear(colour), 1.0)
    if image is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    if normal is not None:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = normal_strength
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = normal
        nt.links.new(ntex.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*srgb_to_linear(emission), 1.0)
        bsdf.inputs["Emission Strength"].default_value = 0.6
    if alpha:
        for prop, val in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
            try:
                setattr(mat, prop, val)
            except (AttributeError, TypeError):
                pass
    return mat


def smooth_mesh(obj, iterations=3, factor=0.45):
    """Relax vertex positions so hard strip edges soften (rest pose, before any shape keys exist on obj)."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    for _ in range(iterations):
        bmesh.ops.smooth_vert(bm, verts=bm.verts, factor=factor, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def set_single_material(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def parse_mhmat(path):
    info = {}
    if not path or not os.path.exists(path):
        return info
    base = os.path.dirname(path)
    for line in open(path, encoding="utf8", errors="ignore"):
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0] in ("diffuseTexture", "normalmapTexture", "bumpTexture", "aomapTexture"):
            p = os.path.join(base, parts[1])
            if os.path.exists(p):
                info[parts[0]] = p
    return info


# --------------------------------------------------------------------------------------
# MPFB asset helpers
# --------------------------------------------------------------------------------------

def asset_path(filename, subdir):
    p = AssetService.find_asset_absolute_path(filename, subdir)
    if not p:
        raise IOError("MPFB asset not found: %s/%s" % (subdir, filename))
    return p


def add_asset(basemesh, kind, name, mhclo_name=None):
    """Add an mhclo asset, returning (object, Mhclo) with the Mhclo kept for refitting morph keys."""
    path = asset_path((mhclo_name or name) + ".mhclo", kind)
    mh = Mhclo()
    mh.load(path)
    obj = HumanService.add_mhclo_asset(path, basemesh, asset_type=kind, subdiv_levels=1)
    return obj, mh, path


def mhclo_fitter(mh):
    """Return fit(base_co (N,3)) -> asset coords (M,3), following MPFB's mhclo fitting rules."""
    n = len(mh.verts)
    v = np.zeros((n, 3), dtype=np.int64)
    w = np.zeros((n, 3))
    o = np.zeros((n, 3))
    for i in range(n):
        d = mh.verts[i]
        v[i], w[i], o[i] = d["verts"], d["weights"], d["offsets"]

    def sizes(base):
        sx = abs(base[mh.x_scale[0], 0] - base[mh.x_scale[1], 0]) / mh.x_scale[2]
        sy = abs(base[mh.y_scale[0], 2] - base[mh.y_scale[1], 2]) / mh.y_scale[2]
        sz = abs(base[mh.z_scale[0], 1] - base[mh.z_scale[1], 1]) / mh.z_scale[2]
        return sx, sy, sz

    def fit(base, size=None):
        sx, sy, sz = size or sizes(base)
        off = np.stack([o[:, 0] * sx, o[:, 1] * sz, o[:, 2] * sy], axis=1)
        return base[v[:, 0]] * w[:, :1] + base[v[:, 1]] * w[:, 1:2] + base[v[:, 2]] * w[:, 2:3] + off

    fit.sizes = sizes
    return fit


def mesh_co(obj_or_key):
    data = obj_or_key.data.vertices if hasattr(obj_or_key, "type") else obj_or_key.data
    a = np.empty(len(data) * 3, dtype=np.float64)
    data.foreach_get("co", a)
    return a.reshape(-1, 3)


def set_key_co(key, arr):
    key.data.foreach_set("co", np.ascontiguousarray(arr, dtype=np.float64).ravel())


def data_root():
    roots = AssetService.get_asset_roots("targets")
    for r in roots:
        if os.path.isdir(os.path.join(r, "faceunits")) and os.path.isdir(os.path.join(r, "visemes")):
            return r
    raise IOError("targets/faceunits and targets/visemes not found in MPFB asset roots: %s" % roots)


# --------------------------------------------------------------------------------------
# Face shape keys
# --------------------------------------------------------------------------------------

COMBINED_KEYS = {
    "blink": {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
    "mouth_open": {"jawOpen": 1.0, "mouthLowerDownLeft": 0.25, "mouthLowerDownRight": 0.25},
    "smile": {"mouthSmileLeft": 1.0, "mouthSmileRight": 1.0, "cheekSquintLeft": 0.4, "cheekSquintRight": 0.4},
}


def bake_rest_expression(objs, expr):
    """Make a face-key mix the resting face: its offset is added to the Basis and to every other shape key of each
    object, so all keys keep their relative motion (talking and blinking still work on top of the new rest)."""
    for obj in objs:
        sk = obj.data.shape_keys
        if sk is None:
            continue
        kb = sk.key_blocks
        basis = mesh_co(kb["Basis"])
        delta = sum(((mesh_co(kb[n]) - basis) * w for n, w in expr.items() if n in kb), np.zeros_like(basis))
        if not np.any(delta):
            continue
        for k in kb:
            set_key_co(k, mesh_co(k) + delta)
        log("rest expression on %s: max offset %.1f mm" % (obj.name, float(np.abs(delta).max()) * 1000))


def add_face_keys(basemesh):
    """Load faceunit + viseme targets onto the body as shape keys (value 0) and add combined keys.

    Returns the list of face key names (excluding Basis and the $md macro keys)."""
    root = data_root()
    names = []
    for sub in ("faceunits", "visemes"):
        for f in sorted(glob.glob(os.path.join(root, sub, "*.target"))):
            nm = os.path.basename(f)[:-len(".target")]
            TargetService.load_target(basemesh, f, weight=0.0, name=nm)
            names.append(nm)
    kb = basemesh.data.shape_keys.key_blocks
    basis = mesh_co(kb["Basis"])
    for combo, parts in COMBINED_KEYS.items():
        delta = sum((mesh_co(kb[k]) - basis) * wt for k, wt in parts.items())
        key = basemesh.shape_key_add(name=combo, from_mix=False)
        set_key_co(key, basis + delta)
        key.value = 0.0
        names.append(combo)
    for nm in names:
        kb[nm].value = 0.0
    return names


def add_accessory_face_keys(basemesh, acc, mh, key_names, jaw_follow=None):
    """Mirror the body's face keys onto an accessory fitted by mhclo (brows, lashes, teeth, tongue).

    jaw_follow: None for rigid-fit mhclo accessories; otherwise (centre, lower_mask_fn, weight)
    to move the lower part with the jaw motion."""
    kb = basemesh.data.shape_keys.key_blocks
    tmp = basemesh.shape_key_add(name="tmp_mix", from_mix=True)
    base_mix = mesh_co(tmp)
    basemesh.shape_key_remove(tmp)
    basis = mesh_co(kb["Basis"])
    acc_now = mesh_co(acc)
    acc.shape_key_add(name="Basis", from_mix=False)
    if jaw_follow is None:
        fit = mhclo_fitter(mh)
        size = fit.sizes(base_mix)
        err = np.abs(fit(base_mix, size) - acc_now).max()
        if err > 1e-3:
            log("WARNING: %s neutral refit differs by %.4f m" % (acc.name, err))
    for nm in key_names:
        delta = mesh_co(kb[nm]) - basis
        if jaw_follow is None:
            co = fit(base_mix + delta, size)
        else:
            sel, lower, wt = jaw_follow
            move = delta[sel].mean(axis=0) * wt
            co = acc_now + lower[:, None] * move[None, :]
        key = acc.shape_key_add(name=nm, from_mix=False)
        set_key_co(key, co)
        key.value = 0.0


def teeth_lower_mask(obj):
    """1.0 for vertices that move with the jaw. Each tooth is its own mesh island and moves whole with the arch
    it belongs to (split at the median tooth height); a per-vertex height split cut the upper incisors in half,
    so they stretched down with the jaw and only two fang-like canines stayed visible. The gum island, which
    spans both arches, is split per vertex at the same height."""
    co = mesh_co(obj)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    comp = np.full(len(bm.verts), -1)
    n = 0
    for v in bm.verts:
        if comp[v.index] >= 0:
            continue
        stack = [v]
        comp[v.index] = n
        while stack:
            x = stack.pop()
            for e in x.link_edges:
                y = e.other_vert(x)
                if comp[y.index] < 0:
                    comp[y.index] = n
                    stack.append(y)
        n += 1
    bm.free()
    sizes = np.bincount(comp)
    centres = np.array([co[comp == i, 2].mean() for i in range(n)])
    teeth = [i for i in range(n) if sizes[i] < 0.2 * len(co)]
    split = float(np.median(centres[teeth])) if teeth else float(co[:, 2].mean())
    mask = np.zeros(len(co))
    for i in range(n):
        sel = comp == i
        mask[sel] = (centres[i] < split) if i in teeth else (co[sel, 2] < split)
    log("teeth: %d islands, %d teeth, %d move with the jaw" % (n, len(teeth), sum(1 for i in teeth if centres[i] < split)))
    return mask.astype(np.float64)


MAKEUP = [  # (name, trigger words in the face and eye notes, shape keys whose motion marks the region,
            #  mask threshold, mask exponent, linear colour, strength)
    ("lips", ("red lips", "rouged lips", "lipstick", "glossy lips", "red glossy", "deep red"),
     "LIPS", 0.0, 1.0, (0.30, 0.015, 0.04), 0.9),
    # every face has lips a little redder and darker than its skin; without this the male mouth was a hole in skin
    ("natural_lips", ("*",), "LIPS", 0.0, 1.0, (0.36, 0.11, 0.09), 0.38),
    ("lids", ("eye shadow", "eyeshadow", "dark-lined", "kohl"), ("eyeBlinkLeft", "eyeBlinkRight"), 0.25, 1.0,
     (0.10, 0.04, 0.14), 0.55),
    ("cheeks", ("rouge", "rouged cheek", "blush"), ("cheekSquintLeft", "cheekSquintRight"), 0.45, 2.0,
     (0.55, 0.16, 0.25), 0.22),
]


def apply_makeup(desc, basemesh, img, teeth_co=None):
    """Paint makeup named in the face and eye notes into the skin texture. Each region is the set of vertices a face
    shape key moves most (lip roll for the lips, blink for the lids, cheek squint for the cheeks); the per-vertex mask
    is rasterized over the mesh triangles in UV space and the texture is blended toward the colour, keeping its
    detail. Painting the texture (not the shader) carries the makeup into model.glb."""
    notes = (desc.face + " " + flat(getattr(desc, "eyes", ""))).lower()
    layers = [l for l in MAKEUP if l[1] == ("*",) or has(notes, *l[1])]
    if any(l[0] == "lips" for l in layers):  # lipstick replaces the natural lip tint
        layers = [l for l in layers if l[0] != "natural_lips"]
    if not layers or img is None:
        return
    kb = basemesh.data.shape_keys.key_blocks
    basis = mesh_co(kb["Basis"])
    W, H = img.size
    px = np.empty(W * H * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(H, W, 4)
    me = basemesh.data
    me.calc_loop_triangles()
    uvl = me.uv_layers.active.data
    tris = [(t.vertices[:], t.loops[:]) for t in me.loop_triangles]
    luv = np.array([d.uv[:] for d in uvl]) * np.array([W, H])
    lum = lambda c: 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
    for name, _, keys, thr, expo, colour, strength in layers:
        if keys == "LIPS" and teeth_co is None:
            continue
        if keys == "LIPS":
            # find the lips on the shape actually displayed (Basis plus the body and face targets), not the raw base
            # mesh, whose mouth sits where her nose base ends up
            tmp = basemesh.shape_key_add(name="tmp_mix", from_mix=True)
            shown = mesh_co(tmp)
            basemesh.shape_key_remove(tmp)
            m = lip_mask(basemesh, shown, teeth_co)
        else:
            d = sum(np.linalg.norm(mesh_co(kb[k]) - basis, axis=1) for k in keys if k in kb)
            if not np.any(d > 0):
                continue
            m = np.clip((d / np.percentile(d[d > 0], 98) - thr) / (1 - thr), 0, 1) ** expo
        mask = np.zeros((H, W), np.float32)
        n = 0
        for vs, ls in tris:
            w = m[list(vs)]
            if w.max() <= 0:
                continue
            n += 1
            p = luv[list(ls)]
            x0, y0 = np.floor(p.min(0)).astype(int)
            x1, y1 = np.ceil(p.max(0)).astype(int)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
            if x1 < x0 or y1 < y0:
                continue
            yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1] + 0.5
            (ax, ay), (bx, by), (cx, cy) = p
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(den) < 1e-9:
                continue
            l1 = ((by - cy) * (xx - cx) + (cx - bx) * (yy - cy)) / den
            l2 = ((cy - ay) * (xx - cx) + (ax - cx) * (yy - cy)) / den
            l3 = 1 - l1 - l2
            inside = (l1 >= -0.02) & (l2 >= -0.02) & (l3 >= -0.02)
            val = np.where(inside, l1 * w[0] + l2 * w[1] + l3 * w[2], 0).astype(np.float32)
            np.maximum(mask[y0:y1 + 1, x0:x1 + 1], val, out=mask[y0:y1 + 1, x0:x1 + 1])
        a = (strength * mask)[..., None]
        region = mask > 0.3
        ref = float(np.mean(lum(px[..., :3])[region])) if region.any() else 0.5
        target = np.array(colour, np.float32)[None, None, :] * np.clip(lum(px[..., :3]) / max(ref, 1e-3), 0.6, 1.4)[..., None]
        px[..., :3] = px[..., :3] * (1 - a) + target * a
        log("makeup %s: %d triangles, %d px above 0.5" % (name, n, int((mask > 0.5).sum())))
    img.pixels.foreach_set(px.ravel())
    img.update()


def lip_mask(basemesh, basis, teeth_co, upper_mm=11.5, lower_mm=9.5):
    """Per-vertex lip (vermilion) weight from geometry. The mouth line is where the outer skin turns into the mouth:
    edges that join a vertex on the face surface with one well behind it (the mouth interior), near the front of the
    mouth. The lips are the forward-facing skin within a few millimetres of that line, fuller on the lower lip and
    thinner toward the corners. (Shape-key motion marked the skin around the lips, and jawOpen moves the whole
    mouth area of this mesh by about 1 mm, so neither can find the lips.)"""
    me = basemesh.data
    body = basemesh.vertex_groups.get("body")
    # anchor on the teeth, which are fitted to the displayed face and sit in the mouth (the joint-mouth helper ends
    # up at the base of the nose once the face targets are applied, and its cavity search found the nostrils)
    centre = np.array([0.0, teeth_co[:, 1].min(), float(np.median(teeth_co[:, 2]))])
    in_body = np.array([any(g.group == body.index for g in v.groups) for v in me.vertices])
    mid = np.where(in_body & (np.abs(basis[:, 0]) < 0.004) & (np.abs(basis[:, 2] - centre[2]) < 0.006)
                   & (basis[:, 1] < centre[1]) & (basis[:, 1] > centre[1] - 0.04))[0]
    front = basis[mid[np.argmin(basis[mid, 1])]]
    rel = basis - front
    box = in_body & (np.abs(rel[:, 0]) < 0.035) & (np.abs(rel[:, 2]) < 0.02)
    # depth behind the face surface at the same x (2 mm bins), not behind one global front point: the face curves
    # back toward the mouth corners, and the Commander's inner lip is only 11 mm behind his lip front, so a single
    # 12 mm threshold found no cavity at all
    xb = np.floor(rel[:, 0] / 0.002).astype(int)
    front_y = {}
    for i in np.where(box)[0]:
        front_y[xb[i]] = min(front_y.get(xb[i], 1e9), rel[i, 1])
    depth = np.array([rel[i, 1] - front_y.get(xb[i], rel[i, 1]) for i in range(len(rel))])
    outer = box & (depth < 0.006)
    behind = box & (depth >= 0.006)
    # the lips curl continuously into the mouth: flood from the opening (a vertex on the midline 2-4 cm behind the
    # lip front) over everything behind the lip front, then the lip line is the outer skin bordering that region
    adj = [[] for _ in range(len(basis))]
    for e in me.edges:
        a, b = e.vertices
        adj[a].append(b)
        adj[b].append(a)
    seeds = np.where(behind & (np.abs(rel[:, 0]) < 0.006) & (depth > 0.009) & (depth < 0.08)
                     & (np.abs(rel[:, 2]) < 0.012))[0]
    inside = np.zeros(len(basis), bool)
    stack = list(seeds)
    inside[seeds] = True
    while stack:
        i = stack.pop()
        for j in adj[i]:
            if behind[j] and not inside[j]:
                inside[j] = True
                stack.append(j)
    line = [basis[i] for i in np.where(outer)[0] if any(inside[j] for j in adj[i])]
    log("lip search: front %s (teeth %s), box %d, outer %d, behind %d, seeds %d, inside %d, line %d" % (
        np.round(front, 4), np.round(centre, 4), box.sum(), outer.sum(), behind.sum(), len(seeds), inside.sum(), len(line)))
    if line:
        line = np.array(line)
        line = list(line[np.abs(line[:, 2] - np.median(line[:, 2])) < 0.008])
    if not line:
        log("WARNING: no mouth line found; lips not painted")
        return np.zeros(len(basis))
    line = np.unique(np.array(line), axis=0)
    cx = float(np.median(line[:, 0]))
    half = max(0.015, float(np.percentile(np.abs(line[:, 0] - cx), 95)))
    # a smooth mouth line z(x), then the lips as bands above and below it that taper to nothing at the corners
    # (an elliptical profile, like real lips), so nothing streaks past the mouth corners
    zfit = np.polyfit(line[:, 0] - cx, line[:, 2], 2)
    m = np.zeros(len(basis))
    for i in np.where(outer)[0]:
        x, z = basis[i, 0] - cx, basis[i, 2]
        t = abs(x) / half
        if t >= 1.0:
            continue
        dz = z - np.polyval(zfit, x)
        h = (upper_mm if dz > 0 else lower_mm) * 0.001 * math.sqrt(1 - t * t)
        if abs(dz) < h:
            u = abs(dz) / h
            m[i] = 1.0 if u < 0.75 else (1 - u) / 0.25
    if os.environ.get("LIP_DEBUG"):
        col = np.where(in_body & (np.abs(basis[:, 0] - cx) < 0.003) & (np.abs(rel[:, 2]) < 0.025) & (rel[:, 1] < 0.03))[0]
        for i in col[np.argsort(-basis[col, 2])]:
            log("LIPDBG dz %+.1f mm  depth %+.1f mm  outer %d  m %.2f" % ((basis[i, 2] - np.polyval(zfit, basis[i, 0] - cx)) * 1000,
                                                                     rel[i, 1] * 1000, outer[i], m[i]))
    log("lip mask: mouth line %d points, half width %.1f mm, %d lip vertices" % (len(line), half * 1000, int((m > 0.5).sum())))
    return m


def mouth_jaw_selection(basemesh):
    """Indices of base vertices on lower lip/chin and the mouth centre (for teeth/tongue jaw motion)."""
    co = mesh_co(basemesh.data.shape_keys.key_blocks["Basis"])
    vg = basemesh.vertex_groups.get("joint-mouth")
    idx = [v.index for v in basemesh.data.vertices if any(g.group == vg.index for g in v.groups)]
    centre = co[idx].mean(axis=0)
    d = co - centre
    near = (np.linalg.norm(d, axis=1) < 0.06) & (d[:, 2] < -0.004) & (d[:, 1] < 0.01)
    return np.where(near)[0], centre


# --------------------------------------------------------------------------------------
# Posing
# --------------------------------------------------------------------------------------

def _update():
    bpy.context.view_layer.update()


def bone_dir(rig, name):
    pb = rig.pose.bones[name]
    return (pb.tail - pb.head).normalized()


def aim_bone(rig, name, target_dir):
    """Rotate pose bone `name` (and, through the hierarchy, its children) so it points along target_dir
    (armature space)."""
    pb = rig.pose.bones[name]
    q = bone_dir(rig, name).rotation_difference(Vector(target_dir).normalized())
    m = pb.matrix.copy()
    loc = m.translation.copy()
    new = (q.to_matrix() @ m.to_3x3()).to_4x4()
    new.translation = loc
    pb.matrix = new
    _update()


def aim_at(rig, name, target_point):
    pb = rig.pose.bones[name]
    aim_bone(rig, name, Vector(target_point) - pb.head)


def rotate_bone(rig, name, axis, deg, pivot="head"):
    pb = rig.pose.bones[name]
    p = pb.head.copy() if pivot == "head" else pb.tail.copy()
    r = Matrix.Rotation(math.radians(deg), 4, Vector(axis).normalized())
    pb.matrix = Matrix.Translation(p) @ r @ Matrix.Translation(-p) @ pb.matrix
    _update()


def twist_bone(rig, name, deg):
    rotate_bone(rig, name, bone_dir(rig, name), deg)


def pose_relaxed(rig):
    P = rig.pose.bones
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        aim_bone(rig, "upperarm_" + side, (sgn * 0.16, 0.0, -0.98))
        aim_bone(rig, "lowerarm_" + side, (sgn * 0.12, -0.25, -0.96))
        aim_bone(rig, "hand_" + side, (sgn * 0.08, -0.2, -0.97))


def pose_reclining_arms(rig):
    """Propped on the character's left elbow, right hand reaching forward (applied in standing frame
    before the whole rig is laid on its side)."""
    P = rig.pose.bones
    # lower (left) arm: upper arm along the pillow direction (towards head = +Z after rotation), elbow bent
    aim_bone(rig, "upperarm_l", (0.55, -0.25, -0.8))
    aim_bone(rig, "lowerarm_l", (0.2, -0.85, 0.5))
    aim_bone(rig, "hand_l", (0.0, -0.9, 0.35))
    # upper (right) arm: forward and down onto the surface in front of the body
    aim_bone(rig, "upperarm_r", (-0.35, -0.6, -0.7))
    aim_bone(rig, "lowerarm_r", (-0.2, -0.9, -0.3))
    aim_bone(rig, "hand_r", (-0.1, -0.9, -0.4))


def apply_natural_asymmetry(rig, tilt=1.0):
    """Slight head tilt/turn and uneven shoulders so the pose does not look mechanical."""
    rotate_bone(rig, "clavicle_l", (0, 1, 0), 1.8 * tilt)
    rotate_bone(rig, "clavicle_r", (0, 1, 0), 1.0 * tilt)
    rotate_bone(rig, "spine_03", (0, 0, 1), 3.0 * tilt)
    rotate_bone(rig, "neck_01", (0, 1, 0), -2.5 * tilt)
    rotate_bone(rig, "head", (0, 1, 0), -3.5 * tilt)
    rotate_bone(rig, "head", (0, 0, 1), -5.0 * tilt)
    rotate_bone(rig, "head", (1, 0, 0), 1.5 * tilt)


def pose_legs_standing(rig, apart=0.0):
    if apart:
        rotate_bone(rig, "thigh_l", (0, 1, 0), -apart)
        rotate_bone(rig, "thigh_r", (0, 1, 0), apart)
        rotate_bone(rig, "foot_l", (0, 1, 0), apart)
        rotate_bone(rig, "foot_r", (0, 1, 0), -apart)


def pose_legs_reclining(rig):
    """Legs together, hips and knees softly bent, lower leg trailing behind."""
    aim_bone(rig, "thigh_l", (0.12, -0.55, -0.82))
    aim_bone(rig, "calf_l", (0.1, 0.25, -0.95))
    aim_bone(rig, "foot_l", (0.0, -0.75, -0.6))
    aim_bone(rig, "thigh_r", (-0.0, -0.62, -0.78))
    aim_bone(rig, "calf_r", (-0.05, 0.25, -0.95))
    aim_bone(rig, "foot_r", (0.0, -0.75, -0.6))


# --------------------------------------------------------------------------------------
# Clothes
# --------------------------------------------------------------------------------------

def select_only(obj):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def split_loose(obj):
    select_only(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="LOOSE")
    bpy.ops.object.mode_set(mode="OBJECT")
    parts = [o for o in bpy.context.view_layer.objects if o.name.startswith(obj.name.split(".")[0]) and o.type == "MESH"
             and o.get("_split_from") is None and (o == obj or o.name.startswith(obj.name))]
    return parts


def object_center_z(obj):
    return float(mesh_co(obj)[:, 2].mean())


def cut_faces(obj, keep_fn):
    """Delete faces of obj for which keep_fn(face_center) is false (rest-pose coordinates)."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    kill = [f for f in bm.faces if not keep_fn(f.calc_center_median())]
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    for v in [v for v in bm.verts if not v.link_faces]:
        bm.verts.remove(v)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def material_for_cloth(name, asset_dir_name, kind, colour, textured=False, roughness=0.8, metallic=0.0,
                       normal_strength=0.6, mix=0.95, specular=0.35):
    info = parse_mhmat(asset_path(asset_dir_name + ".mhmat", "clothes"))
    img = None
    if textured and "diffuseTexture" in info:
        img = tint_image(load_image(info["diffuseTexture"]), colour, mix=mix, name=name + "_tex")
    nrm = load_image(info["normalmapTexture"], "Non-Color") if "normalmapTexture" in info else None
    return principled_material(name, colour=colour, image=img, normal=nrm, roughness=roughness, metallic=metallic,
                               normal_strength=normal_strength, specular=specular)


def add_shoes(basemesh, colour, asset="shoes02"):
    obj, mh, path = add_asset(basemesh, "clothes", asset)
    set_single_material(obj, principled_material("shoes", colour=colour, roughness=0.5, specular=0.4))
    obj["role"] = "shoes"
    log("shoes", asset, obj.name)
    return [obj]


def hide_body_under(basemesh, garments, hem_margin=0.045, depth=0.05, log_fn=None):
    """Take skin that a garment covers out of the 'body' vertex group, so it is masked in renders and deleted from the
    export like MPFB helper geometry. Skin under cloth is never seen, and when a pose pushes it outward (a shoulder
    rolling forward under a shirt) it pokes through. MPFB's own clothes delete groups are conservative and live in
    Mask modifiers that the export bake does not apply.

    Run in the rest pose. A body vertex is covered when the nearest garment surface is within `depth`, the vertex is
    behind that surface, and the surface point is more than `hem_margin` from the garment's open edges (hems, collar,
    cuffs). The margin is generous because you can see several centimetres up into a loose sleeve; at 2 cm the
    Commander's sleeve openings showed dark holes."""
    vg = basemesh.vertex_groups.get("body")
    bbm = pose_check.posed_bmesh(basemesh)
    body_co = np.array([v.co[:] for v in bbm.verts])
    bbm.free()
    in_body = np.array([any(g.group == vg.index for g in v.groups) for v in basemesh.data.vertices])
    hidden = np.zeros(len(body_co), bool)
    for g in garments:
        gbm = pose_check.posed_bmesh(g)
        gbm.normal_update()
        tree = BVHTree.FromBMesh(gbm)
        hem = [v.co.copy() for v in gbm.verts if any(e.is_boundary for e in v.link_edges)]
        if not hem:
            # closed shells (the body-copy tops and skirts) have no hem to keep a margin from, and their ragged
            # outlines do not cover everything inside them: hiding skin there opened holes around the Syreen's top
            gbm.free()
            if log_fn:
                log_fn("hide_body_under %s: closed shell, skin kept" % g.name)
            continue
        kd = KDTree(len(hem))
        for i, c in enumerate(hem):
            kd.insert(c, i)
        kd.balance()
        near = []
        for i in np.where(in_body & ~hidden)[0]:
            hit = tree.find_nearest(Vector(body_co[i]), depth)
            if hit[0] is None:
                continue
            loc, nrm = hit[0], hit[1]
            near.append((i, (Vector(body_co[i]) - loc).dot(nrm), loc))
        # garment normals usually face outward; if most skin near this garment reads as in front of it, they face in
        flip = -1.0 if sum(1 for _, d, _ in near if d > 0) > len(near) / 2 else 1.0
        n = 0
        for i, d, loc in near:
            if flip * d < 0 and kd.find(loc)[2] > hem_margin:
                hidden[i] = True
                n += 1
        gbm.free()
        if log_fn:
            log_fn("hide_body_under %s: %d skin vertices covered (%d hem points)" % (g.name, n, len(hem)))
    idx = [int(i) for i in np.where(hidden)[0]]
    if idx:
        vg.remove(idx)
        # still body for collision tests: an arm through the chest is wrong even where a shirt covers the chest
        cov = basemesh.vertex_groups.get("covered") or basemesh.vertex_groups.new(name="covered")
        cov.add(idx, 1.0, "REPLACE")
    return len(idx)


def cling_garment(garment, basemesh, rig, offset=0.005, strength=1.0, log_fn=None):
    """Pull a loose garment onto the body: each vertex further than `offset` from the skin moves toward the nearest
    skin point plus `offset` along its normal, then takes the skin weights of the nearest body vertex, so a sleeve
    follows the upper arm as one piece instead of standing off it as a stiff shell the arm turns inside. Runs in
    the rest pose. Only real skin ('body' or 'covered' groups) is used; MPFB's hidden helper geometry would pull
    the cloth onto a phantom surface."""
    gi = {g.name: g.index for g in basemesh.vertex_groups}
    real = {gi[n] for n in ("body", "covered") if n in gi}
    skin = np.array([any(g.group in real and g.weight > 0 for g in v.groups) for v in basemesh.data.vertices])
    # the rest shape as displayed (shape key mix) on the original topology: the evaluated mesh has been through
    # MPFB's Mask and Subdivision modifiers, so its vertex numbering no longer matches the skin groups
    tmp = basemesh.shape_key_add(name="_cling_mix", from_mix=True) if basemesh.data.shape_keys else None
    co = mesh_co(tmp) if tmp is not None else mesh_co(basemesh)
    if tmp is not None:
        basemesh.shape_key_remove(tmp)
    co = np.array([(basemesh.matrix_world @ Vector(c))[:] for c in co])
    bm = bmesh.new()
    bm.from_mesh(basemesh.data)
    bm.verts.ensure_lookup_table()
    for v in bm.verts:
        v.co = Vector(co[v.index])
    bm.normal_update()
    kill = [f for f in bm.faces if not all(skin[v.index] for v in f.verts)]
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    bm.verts.ensure_lookup_table()
    tree = BVHTree.FromBMesh(bm)
    gm = garment.matrix_world
    gmi = gm.inverted()
    keys = garment.data.shape_keys
    moved = 0
    for v in garment.data.vertices:
        p = gm @ v.co
        hit = tree.find_nearest(p)
        if hit[0] is None:
            continue
        d = (p - hit[0]).dot(hit[1])
        # both ways: cloth standing off the skin comes in, cloth that sank into the skin comes out
        if d > offset or d < offset * 0.8:
            q = p.lerp(hit[0] + hit[1] * offset, strength)
            v.co = gmi @ q
            moved += 1
    if keys:
        for k in keys.key_blocks:
            for i, v in enumerate(garment.data.vertices):
                k.data[i].co = v.co
    bm.free()
    # weights: those of the nearest real skin vertex in the same rest shape
    real_idx = np.where(skin)[0]
    kd = KDTree(len(real_idx))
    for i in real_idx:
        kd.insert(Vector(co[i]), int(i))
    kd.balance()
    names = {g.index: g.name for g in basemesh.vertex_groups}
    for g in list(garment.vertex_groups):
        garment.vertex_groups.remove(g)
    made = {}
    for v in garment.data.vertices:
        _, i, _ = kd.find(gm @ v.co)
        for g in basemesh.data.vertices[i].groups:
            n = names[g.group]
            if n in ("body", "covered") or n.startswith(("helper", "joint", "HelperGeometry", "JointCubes", "Left",
                                                          "Mid", "Right")):
                continue
            if n not in made:
                made[n] = garment.vertex_groups.new(name=n)
            made[n].add([v.index], g.weight, "REPLACE")
    garment["clung"] = True
    if log_fn:
        log_fn("cling %s: %d of %d vertices pulled onto the body (offset %.1f mm)"
               % (garment.name, moved, len(garment.data.vertices), offset * 1000))
    return moved


def add_knit(mat, scale=900.0, strength=0.12, mottle=0.0):
    """Fine procedural knit for a cotton or heather shirt: high-frequency noise as bump, and a low-frequency
    lightness mottle on the base colour (heathered yarn), so the cloth has grain without a printed pattern."""
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = scale
    fine.inputs["Detail"].default_value = 2.0
    nt.links.new(tc.outputs["Object"], fine.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = 0.0005
    nt.links.new(fine.outputs["Fac"], bump.inputs["Height"])
    old_n = bsdf.inputs["Normal"].links[0].from_socket if bsdf.inputs["Normal"].links else None
    if old_n is not None:
        nt.links.new(old_n, bump.inputs["Normal"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    if mottle and not bsdf.inputs["Base Color"].links:
        # (a procedural link on Base Color does not survive glTF export, which then writes a white shirt)
        base = tuple(bsdf.inputs["Base Color"].default_value)
        coarse = nt.nodes.new("ShaderNodeTexNoise")
        coarse.inputs["Scale"].default_value = scale / 8
        nt.links.new(tc.outputs["Object"], coarse.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = tuple(c * (1 - mottle) for c in base[:3]) + (1,)
        ramp.color_ramp.elements[1].color = tuple(min(1, c * (1 + mottle)) for c in base[:3]) + (1,)
        nt.links.new(coarse.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])


def add_outfit(desc, basemesh, rig, height):
    """Dress the human; returns list of cloth/trim objects."""
    objs = []
    text = desc.clothing
    P = {}
    if desc.female:
        if has(text, "bra", "bustier", "bikini", "breastplate", "brassiere", "halter", "cups") or has(text, "gold", "sarong", "drape", "skirt", "dress", "robe"):
            return add_bustier_outfit(desc, basemesh, rig, height)
        asset = "female_casualsuit01"
    else:
        asset = "male_worksuit01" if has(text, "overall", "worksuit", "coverall") else (
            "male_casualsuit05" if has(text, "jacket", "coat") else "male_casualsuit04")
    obj, mh, path = add_asset(basemesh, "clothes", asset)
    parts = split_loose(obj)
    log("outfit", asset, "parts:", [(p.name, round(object_center_z(p), 2)) for p in parts])
    shirt_col = colour_near(text, ("shirt", "t-shirt", "tee", "top", "tunic", "uniform", "jacket")) or (0.42, 0.43, 0.45)
    trou_col = colour_near(text, ("trouser", "pants", "slacks", "jean", "leggings", "bottoms")) or tuple(v * 0.6 for v in shirt_col)
    zsplit = 0.62 * height
    for p in parts:
        top = object_center_z(p) > zsplit
        if top:
            # plain colour: the asset's diffuse texture is a printed design (white piping, a collar panel); a woven or
            # heathered shirt gets a fine procedural knit as bump and a slight colour mottle instead
            woven = has(text, "weave", "heather", "knit", "cotton", "jersey")
            mat = material_for_cloth("cloth_top", asset, "clothes", shirt_col, textured=False, roughness=0.9)
            if woven:
                add_knit(mat)
            p["role"] = "top"
        else:
            mat = material_for_cloth("cloth_bottom", asset, "clothes", trou_col, textured=False, roughness=0.85, normal_strength=0.15)
            p["role"] = "bottom"
        set_single_material(p, mat)
        objs.append(p)
    if has(text, "belt"):
        top = next((p for p in objs if p.get("role") == "top"), None)
        bot = next((p for p in objs if p.get("role") == "bottom"), None)
        if top is not None and bot is not None:
            zb = mesh_co(bot)[:, 2].max()
            if desc.shirtless or has(text, "cropped", "midriff", "short shirt"):
                zt = mesh_co(top)[:, 2]
                cut_faces(top, lambda c: c.z > zb + 0.012 or c.z > zt.min() + 0.4)
            else:
                # full-length shirt: a leather band cut from the shirt itself sits over it at the waist and the
                # shirt is cut off at the band's top edge, so the belt stays visible in every view
                band = make_shirt_belt(top, rig, colour_near(text, ("belt",)), zb - 0.045, zb + 0.032)  # the front waistband dips below zb
                objs.extend(band)
                belt = None
        if not (desc.shirtless or has(text, "cropped", "midriff", "short shirt")):
            belt = None
        else:
            belt = make_belt(objs, basemesh, colour_near(text, ("belt",)) or (0.04, 0.04, 0.045), height)
        if belt:
            objs.append(belt)
    if not desc.female and not has(text, "barefoot", "bare feet", "sandal") or has(text, "shoes", "boots"):
        objs.extend(add_shoes(basemesh, colour_near(text, ("shoes", "boots", "shoe")) or (0.035, 0.035, 0.04)))
    if desc.shirtless:
        for p in [p for p in objs if p.get("role") == "top"]:
            objs.remove(p)
            bpy.data.objects.remove(p, do_unlink=True)
        # MPFB masks the body under the whole outfit (shirt included) with one "Delete.<asset>" group; drop that
        # mask, since hide_body_under takes the skin under the trousers out of the body group on its own
        for m in [m for m in basemesh.modifiers if m.type == "MASK" and m.name == "Delete." + asset]:
            basemesh.modifiers.remove(m)
        log("shirtless: top and its body mask removed")
        return objs
    if has(text, "emblem", "badge", "insignia", "patch", "crest", "logo"):
        em_col = colour_near(text, ("emblem", "badge", "insignia", "patch", "crest", "logo")) or (0.1, 0.55, 0.22)
        top = next((p for p in objs if p.get("role") == "top"), None)
        if top is not None:
            objs.extend(make_emblem(top, rig, em_col, height, left=has(text, "left"), right=has(text, "right")) or [])
    return objs


def mixed_co(basemesh):
    """Basemesh vertex coordinates with every shape key at its current value (details and macros)."""
    tmp = basemesh.shape_key_add(name="tmp_mix", from_mix=True)
    co = mesh_co(tmp)
    basemesh.shape_key_remove(tmp)
    return co


def gold_material(name="gold", colour=(0.86, 0.62, 0.18), roughness=0.22):
    return principled_material(name, colour=colour, roughness=roughness, metallic=1.0, specular=0.6)


def gem_material(name, colour):
    mat = principled_material(name, colour=colour, roughness=0.05, specular=0.9)
    mat.node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 1.0
    return mat


def new_mesh_object(name, bm, material, basemesh):
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    for poly in me.polygons:
        poly.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.matrix_world = basemesh.matrix_world
    me.materials.append(material)
    return ob


def skin_to_body(ob, basemesh, rig, co, rigid_at=None):
    bones = {b.name for b in rig.data.bones}
    copy_skin_weights(basemesh, ob, rig, rigid_at=rigid_at, src_co=co, keep_group=lambda n: n in bones)
    if rigid_at is not None:
        # rigid_at ignores keep_group: drop the non-bone groups that came along
        for g in list(ob.vertex_groups):
            if g.name not in bones:
                ob.vertex_groups.remove(g)


def body_shell(basemesh, co, keep_fn, offset, thickness=0.0035, bone_prefixes=None, rig=None, min_share=0.6):
    """Thin shell hugging the body: faces of the body (helper geometry excluded) whose centre passes keep_fn,
    pushed `offset` along their normals and thickened outwards. The shell keeps the body's own vertex weights, so
    it deforms exactly like the skin underneath in any pose. bone_prefixes restricts the faces to those whose
    vertices are mostly (min_share) weighted to bones with these name prefixes (torso, legs, ... without arms).
    Returns a bmesh in basemesh-local space."""
    bm = bmesh.new()
    bm.from_mesh(basemesh.data)
    for layer in list(bm.verts.layers.shape):
        bm.verts.layers.shape.remove(layer)
    bm.verts.ensure_lookup_table()
    for v in bm.verts:
        v.co = Vector(co[v.index])
    deform = bm.verts.layers.deform.verify()
    body = basemesh.vertex_groups["body"].index
    wanted = {g.index for g in basemesh.vertex_groups if bone_prefixes and g.name.startswith(tuple(bone_prefixes))}
    bone_groups = {g.index for g in basemesh.vertex_groups if rig is not None and g.name in rig.data.bones}

    def share(v):
        tot = sum(w for i, w in v[deform].items() if i in bone_groups) or 1.0
        return sum(w for i, w in v[deform].items() if i in wanted) / tot

    def region_ok(f):
        return not bone_prefixes or all(share(v) >= min_share for v in f.verts)

    bm.normal_update()
    kill = [f for f in bm.faces if not (all(body in v[deform] for v in f.verts) and region_ok(f)
                                        and keep_fn(f.calc_center_median(), f.normal))]
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    for v in [v for v in bm.verts if not v.link_faces]:
        bm.verts.remove(v)
    for v in bm.verts:
        v.co = v.co + v.normal * (offset(v.co) if callable(offset) else offset)
    bmesh.ops.solidify(bm, geom=list(bm.faces), thickness=thickness)
    return bm


def shell_object(name, bm, material, basemesh, rig):
    """Object from a body_shell bmesh, skinned with the body's exact vertex weights (groups kept in the same order)."""
    ob = new_mesh_object(name, bm, material, basemesh)
    bones = {b.name for b in rig.data.bones}
    for g in basemesh.vertex_groups:
        ob.vertex_groups.new(name=g.name)
    # new_mesh_object wrote the deform layer, so only the group names were missing; drop non-bone groups
    for g in list(ob.vertex_groups):
        if g.name not in bones:
            ob.vertex_groups.remove(g)
    ob.parent = rig
    ob.modifiers.new("Armature", "ARMATURE").object = rig
    return ob


def bone_axis_filter(rig, bone, t0, t1, max_radius):
    b = rig.data.bones[bone]
    head, tail = Vector(b.head_local), Vector(b.tail_local)
    axis = tail - head
    L2 = axis.length_squared

    def keep(c, n):
        t = (c - head).dot(axis) / L2
        if not t0 <= t <= t1:
            return False
        return ((c - head) - axis * t).length < max_radius
    return keep


def make_ring_band(basemesh, rig, co, bone, t0, t1, name, material, offset=0.004, radius=0.09):
    bm = body_shell(basemesh, co, bone_axis_filter(rig, bone, t0, t1, radius), offset)
    return shell_object(name, bm, material, basemesh, rig)


def make_gem(name, centre, radius, material, basemesh, rig, co, scale=(1, 1, 1)):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=radius)
    for v in bm.verts:
        v.co = Vector((v.co.x * scale[0], v.co.y * scale[1], v.co.z * scale[2])) + centre
    ob = new_mesh_object(name, bm, material, basemesh)
    skin_to_body(ob, basemesh, rig, co, rigid_at=Vector(centre))
    return ob


def bust_apex(co, height):
    """Most forward point of the breasts (off the midline, above the ribs) and the sternum depth at that height."""
    sel = (co[:, 2] > 0.70 * height) & (co[:, 2] < 0.80 * height) & (np.abs(co[:, 0]) > 0.035) & (np.abs(co[:, 0]) < 0.13)
    idx = np.where(sel)[0]
    i = idx[np.argmin(co[idx, 1])]
    apex = np.array(co[i], dtype=np.float64)
    mid = (np.abs(co[:, 2] - apex[2]) < 0.02) & (np.abs(co[:, 0]) < 0.015)
    apex[0] = 0.0
    if mid.any():
        apex[1] = float(co[mid][:, 1].min())
    return apex


def make_skirt(basemesh, rig, co, z_top, z_bot, material, flare=0.10, for_cloth=False):
    """Long draped skirt: rings follow the widest body extent at each height (both legs together),
    flaring below the knees. Skinned from the nearest body vertices."""
    # rings are sized to the legs and hips only: at rest the hands hang beside the thighs, and a tube around them
    # dragged the skirt along with the posed hand (the Syreen's skirt wrapped her hand on the console)
    names = {g.index: g.name for g in basemesh.vertex_groups}
    bi = basemesh.vertex_groups["body"].index
    arm = ("upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky")

    def leg_or_hip(v):
        if not any(g.group == bi for g in v.groups):
            return False
        best = max((g for g in v.groups if names[g.group] in rig.pose.bones), key=lambda g: g.weight, default=None)
        return best is not None and not names[best.group].startswith(arm)
    body = np.array([v.index for v in basemesh.data.vertices if leg_or_hip(v)])
    pts = co[body]
    cy = float(pts[(pts[:, 2] > z_bot) & (pts[:, 2] < z_top)][:, 1].mean())
    nz, na = 30, 40
    bm = bmesh.new()
    rings = []
    for iz in range(nz + 1):
        t = iz / nz
        z = z_top + (z_bot - z_top) * t
        sl = pts[np.abs(pts[:, 2] - z) < 0.025]
        ring = []
        for ia in range(na):
            a = 2 * math.pi * ia / na
            d = np.array([math.sin(a), -math.cos(a)])  # a=0 faces the front (-Y)
            rel = sl[:, :2] - np.array([0.0, cy])
            proj = rel @ d
            perp = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
            ok = (proj > 0) & (perp < 0.05 + 0.04 * abs(d[0]))
            ext = float(proj[ok].max()) if ok.any() else 0.0
            ring.append(ext)
        ring = np.array(ring)
        # smooth: skirt cloth bridges between the legs instead of following each calf
        k = 3
        sm = np.array([ring[(np.arange(na) + j) % na] for j in range(-k, k + 1)]).max(axis=0)
        sm = np.array([sm[(np.arange(na) + j) % na] for j in range(-2, 3)]).mean(axis=0)
        r = sm + 0.012 + flare * max(0.0, t - 0.35) ** 1.5 + 0.015 * math.sin(6 * math.pi * t) * t
        verts = []
        for ia in range(na):
            a = 2 * math.pi * ia / na
            wob = 1.0 + 0.05 * t * math.sin(5 * a + 3 * t)
            verts.append(bm.verts.new((math.sin(a) * r[ia] * wob, cy - math.cos(a) * r[ia] * wob, z)))
        rings.append(verts)
    for iz in range(nz):
        for ia in range(na):
            bm.faces.new((rings[iz][ia], rings[iz][(ia + 1) % na], rings[iz + 1][(ia + 1) % na], rings[iz + 1][ia]))
    if not for_cloth:
        bmesh.ops.solidify(bm, geom=list(bm.faces), thickness=0.004)
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    ob = new_mesh_object("Human.skirt", bm, material, basemesh)
    skin_to_body(ob, basemesh, rig, co)
    if for_cloth:
        # waistband rows are pinned during the drape simulation
        pin = ob.vertex_groups.new(name="cloth_pin")
        zs = np.array([v.co.z for v in ob.data.vertices])
        top = zs.max()
        for v in ob.data.vertices:
            w = float(np.clip((v.co.z - (top - 0.07)) / 0.05, 0, 1))
            if w > 0:
                pin.add([v.index], w, "REPLACE")
        ob["drape"] = True
    return ob


def make_fitted_skirt(basemesh, rig, co, z_top, z_bot, material):
    """Satin skirt as a solidified copy of the hip and leg skin: it carries the body's own weights, so in any pose
    it follows the legs without the flat panels a ring-built skirt produces."""
    def hips_legs(c, n):
        return z_bot < c.z < z_top

    # looser at the hips and knees than at the waist and hem, so the satin hangs as cloth instead of leggings
    h = float(co[:, 2].max())
    prof = [(0.06, 0.020), (0.16, 0.026), (0.28, 0.040), (0.40, 0.032), (0.50, 0.034), (0.56, 0.018), (0.585, 0.008)]

    def drape(c):
        f = c.z / h
        return float(np.interp(f, [p[0] for p in prof], [p[1] for p in prof]))

    bm = body_shell(basemesh, co, hips_legs, drape, thickness=0.006, bone_prefixes=("pelvis", "thigh", "calf", "spine_01"), rig=rig)
    return shell_object("Human.skirt", bm, material, basemesh, rig)


def make_dagger(basemesh, rig, co, centre, material, gem_mat):
    bm = bmesh.new()
    parts = []
    blade = bmesh.ops.create_cone(bm, cap_ends=True, segments=4, radius1=0.0, radius2=0.011, depth=0.15)
    for v in blade["verts"]:
        v.co = Vector((v.co.x * 0.45, v.co.y, -v.co.z - 0.0)) + Vector((0, 0, -0.09))  # flat blade, tip down
    guard = bmesh.ops.create_cube(bm, size=1.0)
    for v in guard["verts"]:
        v.co = Vector((v.co.x * 0.055, v.co.y * 0.014, v.co.z * 0.01)) + Vector((0, 0, -0.012))
    grip = bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.007, radius2=0.0055, depth=0.05)
    for v in grip["verts"]:
        v.co = Vector((v.co.x, v.co.y, v.co.z + 0.015))
    pommel = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.011)
    for v in pommel["verts"]:
        v.co = v.co + Vector((0, 0, 0.044))
    rot = Matrix.Rotation(math.radians(8), 4, "Y") @ Matrix.Rotation(math.radians(-6), 4, "X")
    bmesh.ops.transform(bm, matrix=Matrix.Translation(centre) @ rot, verts=list(bm.verts))
    ob = new_mesh_object("Human.dagger", bm, material, basemesh)
    skin_to_body(ob, basemesh, rig, co, rigid_at=Vector(centre))
    objs = [ob]
    objs.append(make_gem("Human.dagger_gem", centre + rot.to_3x3() @ Vector((0, -0.009, -0.012)), 0.008, gem_mat, basemesh, rig, co))
    return objs


def make_circlet(basemesh, rig, co, material, gem_mat):
    """Thin diadem across the forehead, following the skull outline over the front half of the head."""
    head = rig.data.bones["head"]
    hz0 = head.head_local.z
    hz1 = head.tail_local.z
    zc = hz0 + 0.72 * (hz1 - hz0)
    body = basemesh.vertex_groups["body"].index
    idx = np.array([v.index for v in basemesh.data.vertices if any(g.group == body for g in v.groups)])
    pts = co[idx]
    sl = pts[(np.abs(pts[:, 2] - zc) < 0.012) & (pts[:, 2] > hz0)]
    cx, cy = 0.0, float(sl[:, 1].mean())
    bm = bmesh.new()
    n = 40
    span = math.radians(112)
    rings = []
    for zoff in (-0.006, 0.006):
        ring = []
        for i in range(n + 1):
            a = -span + 2 * span * i / n
            d = np.array([math.sin(a), -math.cos(a)])
            rel = sl[:, :2] - np.array([cx, cy])
            proj = rel @ d
            perp = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
            ok = (proj > 0) & (perp < 0.025)
            ext = float(proj[ok].max()) if ok.any() else float(np.abs(proj).max())
            r = ext + 0.0045
            droop = 0.008 * math.sin(a) ** 2  # circlet sits lower over the temples
            ring.append(bm.verts.new((cx + math.sin(a) * r, cy - math.cos(a) * r, zc + zoff - droop)))
        rings.append(ring)
    for i in range(n):
        bm.faces.new((rings[0][i], rings[0][i + 1], rings[1][i + 1], rings[1][i]))
    front = Vector((cx, rings[0][n // 2].co.y, zc + 0.004))
    bmesh.ops.solidify(bm, geom=list(bm.faces), thickness=0.0025)
    ob = new_mesh_object("Human.circlet", bm, material, basemesh)
    skin_to_body(ob, basemesh, rig, co, rigid_at=Vector((cx, cy, zc)))
    objs = [ob]
    gem = make_gem("Human.circlet_gem", Vector(front) + Vector((0, -0.002, 0.004)), 0.0085, gem_mat, basemesh, rig, co, scale=(1, 0.5, 1.3))
    objs.append(gem)
    return objs


def add_bustier_outfit(desc, basemesh, rig, height):
    """Gold bandeau, belt, dagger, armlets, cuff and diadem plus a long satin skirt, all skinned to the rig."""
    text = desc.clothing.lower() + " " + desc.face.lower()
    co = mixed_co(basemesh)
    objs = []
    gold = gold_material()
    ruby = gem_material("gem_ruby", (0.6, 0.02, 0.06))
    emerald = gem_material("gem_emerald", (0.05, 0.5, 0.25))
    apex = bust_apex(co, height)
    log("bust apex", [round(float(x), 3) for x in apex])
    z_bust = float(apex[2])

    # bandeau: two embossed cups, full ring at the back
    def cups(c, n):
        return z_bust - 0.06 < c.z < z_bust + 0.045

    bm = body_shell(basemesh, co, cups, 0.0035, thickness=0.004, bone_prefixes=("spine", "pelvis", "clavicle"), rig=rig)
    objs.append(shell_object("Human.bandeau", bm, gold, basemesh, rig))
    objs.append(make_gem("Human.bandeau_ornament", Vector((0.0, float(apex[1]) - 0.004, z_bust - 0.008)), 0.014, gold, basemesh, rig, co, scale=(0.8, 0.45, 1.5)))
    objs.append(make_gem("Human.bandeau_gem", Vector((0.0, float(apex[1]) - 0.011, z_bust - 0.008)), 0.0065, ruby, basemesh, rig, co))

    # skirt and belt
    z_belt = 0.585 * height
    skirt_mat = principled_material("satin_skirt", colour=(0.16, 0.08, 0.42), roughness=0.45, specular=0.15)
    sheen = skirt_mat.node_tree.nodes["Principled BSDF"].inputs
    if "Sheen Weight" in sheen:
        sheen["Sheen Weight"].default_value = 1.0
        sheen["Sheen Roughness"].default_value = 0.3
        if "Sheen Tint" in sheen:
            sheen["Sheen Tint"].default_value = (0.45, 0.30, 0.85, 1.0)
    ankle = rig.data.bones["foot_l"].head_local.z
    if has(desc.clothing, "drape", "draped", "flowing", "long skirt"):
        # a long draped skirt is simulated as cloth after posing (drape_skirts); a skin copy reads as trousers
        objs.append(make_skirt(basemesh, rig, co, z_belt, ankle - 0.06, skirt_mat, flare=0.14, for_cloth=True))
    else:
        objs.append(make_fitted_skirt(basemesh, rig, co, z_belt, ankle + 0.06, skirt_mat))

    def belt_f(c, n):
        return z_belt - 0.0 < c.z < z_belt + 0.03

    bm = body_shell(basemesh, co, belt_f, 0.012, thickness=0.004, bone_prefixes=("spine", "pelvis"), rig=rig)
    objs.append(shell_object("Human.belt", bm, gold, basemesh, rig))
    body = basemesh.vertex_groups["body"].index
    mid = co[np.array([v.index for v in basemesh.data.vertices if any(g.group == body for g in v.groups)])]
    ws = mid[np.abs(mid[:, 2] - (z_belt + 0.015)) < 0.01]
    front_y = float(ws[np.abs(ws[:, 0]) < 0.03][:, 1].min())
    objs.append(make_gem("Human.belt_gem", Vector((0.0, front_y - 0.010, z_belt + 0.015)), 0.011, ruby, basemesh, rig, co, scale=(1.3, 0.5, 1)))
    for sx in (-0.07, 0.07):
        wy = float(ws[np.abs(ws[:, 0] - sx) < 0.02][:, 1].min())
        objs.append(make_gem("Human.belt_stud", Vector((sx, wy - 0.009, z_belt + 0.015)), 0.0065, emerald, basemesh, rig, co, scale=(1, 0.5, 1)))
    wy = float(ws[np.abs(ws[:, 0] - 0.10) < 0.02][:, 1].min())
    objs.extend(make_dagger(basemesh, rig, co, Vector((0.105, wy - 0.012, z_belt + 0.005)), gold, ruby))

    # armlets and wrist cuff
    for side in ("l", "r"):
        objs.append(make_ring_band(basemesh, rig, co, "upperarm_" + side, 0.40, 0.58, "Human.armlet_" + side, gold, radius=0.1))
    objs.append(make_ring_band(basemesh, rig, co, "lowerarm_r", 0.86, 0.99, "Human.cuff_r", gold, offset=0.0035, radius=0.07))

    if has(text, "diadem", "circlet", "tiara"):
        objs.extend(make_circlet(basemesh, rig, co, gold, ruby))
    return objs


def make_belt(cloth_objs, basemesh, colour, height):
    bottoms = [p for p in cloth_objs if p.get("role") == "bottom"]
    if not bottoms:
        return None
    src = bottoms[0]
    co = mesh_co(src)
    zmax = co[:, 2].max()
    belt = src.copy()
    belt.data = src.data.copy()
    belt.name = "Human.belt"
    bpy.context.scene.collection.objects.link(belt)
    belt.parent = src.parent
    cut_faces(belt, lambda c: c.z > zmax - 0.045)
    for m in list(belt.modifiers):
        if m.type == "SUBSURF":
            belt.modifiers.remove(m)
    sol = belt.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.006
    sol.offset = 1.0
    set_single_material(belt, principled_material("belt", colour=colour, roughness=0.5, specular=0.5))
    return belt


def make_shirt_belt(shirt, rig, colour, z0, z1):
    """Dark leather belt band (z0..z1) copied from the shirt and thickened outwards, plus a square metal buckle at
    the front. The shirt is trimmed at the band's top edge. Returns [belt, buckle]."""
    belt = shirt.copy()
    belt.data = shirt.data.copy()
    belt.name = "Human.belt"
    bpy.context.scene.collection.objects.link(belt)
    belt.parent = shirt.parent
    cut_faces(belt, lambda c: z0 <= c.z <= z1)
    for m in list(belt.modifiers):
        if m.type == "SUBSURF":
            belt.modifiers.remove(m)
    sol = belt.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.012
    sol.offset = 1.0
    # solidify must come before the armature so the thickness is applied in rest pose
    while belt.modifiers[0].type != "SOLIDIFY":
        bpy.context.view_layer.objects.active = belt
        bpy.ops.object.modifier_move_up(modifier="Solidify")
    leather = tuple(v * 0.5 for v in (colour or (0.1, 0.1, 0.11)))
    leather = tuple(min(v, 0.05) for v in leather)
    set_single_material(belt, principled_material("belt", colour=leather, roughness=0.42, specular=0.45))
    # buckle at the front centre, resting on the band surface
    co = mesh_co(belt)
    front = co[np.abs(co[:, 0]) < 0.02]
    front_y = float(front[:, 1].min()) - 0.008
    zc = (z0 + z1) / 2
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * 0.05, v.co.y * 0.01, v.co.z * 0.042)) + Vector((0, front_y, zc))
    # brushed steel: a polished flat plate mirrors the comm lights as sharp dots that read like eyes
    steel = principled_material("buckle", colour=(0.55, 0.56, 0.58), roughness=0.55, specular=0.5, metallic=1.0)
    me = bpy.data.meshes.new("buckle")
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    buckle = bpy.data.objects.new("Human.buckle", me)
    bpy.context.scene.collection.objects.link(buckle)
    me.materials.append(steel)
    copy_skin_weights(shirt, buckle, rig, rigid_at=Vector((0, front_y, zc)))
    cut_faces(shirt, lambda c: c.z > z1 - 0.004)
    return [belt, buckle]


def make_emblem(shirt, rig, colour, height, left=True, right=False):
    """Round chest emblem built from rings projected onto the shirt surface, skinned like the shirt."""
    import bpy_extras  # noqa: F401  (kept for parity with other builders)

    bm_in = bmesh.new()
    bm_in.from_mesh(shirt.data)
    bm_in.verts.ensure_lookup_table()
    co = mesh_co(shirt)
    # the reference sprite and hero render show "left chest" on the image-left of the front view (-X here)
    sx = 1.0 if (right and not left) else -1.0
    centre = Vector((sx * 0.085 * height / 1.75, -1.0, 0.765 * height))
    ray_from = Vector((centre.x, -2.0, centre.z))
    bpy.context.view_layer.update()
    shirt_ev = shirt.evaluated_get(bpy.context.evaluated_depsgraph_get())  # includes the subdivision surface
    ok, hit, nrm, idx = shirt_ev.ray_cast(ray_from, Vector((0, 1, 0)))
    bm_in.free()
    if not ok:
        log("emblem: ray miss")
        return []
    nrm = nrm.normalized()
    ring = []
    for da in range(8):
        ang = 2 * math.pi * da / 8
        okr, hr, nr, _ = shirt_ev.ray_cast(Vector((hit.x + 0.03 * math.cos(ang), -2.0, hit.z + 0.03 * math.sin(ang))), Vector((0, 1, 0)))
        if okr:
            ring.append((hr, nr.normalized()))
    if ring:  # tangent plane lifted above the highest surrounding point so the disc never sinks into the cloth
        nrm = (nrm + sum((n for _, n in ring), Vector())).normalized()
        hit = hit + nrm * max(0.0, max((h - hit).dot(nrm) for h, _ in ring))
    t1 = Vector((1, 0, 0)) - nrm * nrm.x
    t1.normalize()
    t2 = nrm.cross(t1).normalized()
    radius = 0.024 * height / 1.75
    objs = []
    # a pin badge standing proud of the cloth: posing pushes the chest cloth forward a few millimetres (folded arms
    # roll the shoulders in), and at 3.5 mm the shirt rose over the badge edge
    for label, r, lift, col in (("emblem_rim", radius, 0.007, tuple(v * 0.45 for v in colour)),
                                ("emblem_disc", radius * 0.86, 0.0083, colour)):
        bm = bmesh.new()
        rings, segs = 5, 40
        vmap = {}
        for ri in range(rings + 1):
            rr = r * ri / rings
            for si in range(segs if ri else 1):
                a = 2 * math.pi * si / segs
                p = hit + t1 * math.cos(a) * rr + t2 * math.sin(a) * rr
                # flat disc on the tangent plane (surface bulge over a 2.5 cm radius is under 2 mm)
                q = p + nrm * (lift + 0.0025 * (1 - (ri / rings) ** 2))
                vmap[(ri, si)] = bm.verts.new(q)
        for si in range(segs):
            bm.faces.new((vmap[(0, 0)], vmap[(1, si)], vmap[(1, (si + 1) % segs)]))
        for ri in range(1, rings):
            for si in range(segs):
                bm.faces.new((vmap[(ri, si)], vmap[(ri + 1, si)], vmap[(ri + 1, (si + 1) % segs)], vmap[(ri, (si + 1) % segs)]))
        me = bpy.data.meshes.new(label)
        bm.normal_update()
        bm.to_mesh(me)
        bm.free()
        for poly in me.polygons:
            poly.use_smooth = True
        ob = bpy.data.objects.new("Human." + label, me)
        bpy.context.scene.collection.objects.link(ob)
        me.materials.append(principled_material(label, colour=col, roughness=0.3, specular=0.6, metallic=0.2))
        # orient normals outward
        for poly in me.polygons:
            if poly.normal.dot(nrm) < 0:
                me.flip_normals()
                break
        copy_skin_weights(shirt, ob, rig, rigid_at=hit)
        objs.append(ob)
    return objs


def copy_skin_weights(src, dst, rig, rigid_at=None, radius=0.05, src_co=None, keep_group=lambda n: True):
    """Weights for `dst` copied from the nearest `src` vertex; parented/skinned to the same rig.

    With rigid_at (a point) every dst vertex gets the averaged weights of the src vertices within `radius`
    of that point, so a small badge moves as one piece instead of tearing between differently weighted verts."""
    if rigid_at is not None:
        acc = {}
        near = [v for v in src.data.vertices if (v.co - rigid_at).length < radius]
        for v in near:
            for g in v.groups:
                acc[g.group] = acc.get(g.group, 0.0) + g.weight / len(near)
        names = {g.index: g.name for g in src.vertex_groups}
        total = sum(acc.values()) or 1.0
        for gi, w in acc.items():
            vg = dst.vertex_groups.new(name=names[gi])
            vg.add(list(range(len(dst.data.vertices))), w / total, "REPLACE")
        dst.parent = rig
        dst.modifiers.new("Armature", "ARMATURE").object = rig
        return
    kd = KDTree(len(src.data.vertices))
    for v in src.data.vertices:
        kd.insert(src_co[v.index] if src_co is not None else v.co, v.index)
    kd.balance()
    groups = {g.index: dst.vertex_groups.new(name=g.name) for g in src.vertex_groups if keep_group(g.name)}
    for v in dst.data.vertices:
        _, i, _ = kd.find(v.co)
        for g in src.data.vertices[i].groups:
            if g.group in groups:
                groups[g.group].add([v.index], g.weight, "REPLACE")
    dst.parent = rig
    mod = dst.modifiers.new("Armature", "ARMATURE")
    mod.object = rig


# --------------------------------------------------------------------------------------
# Hair, eyes, skin selection
# --------------------------------------------------------------------------------------

def pick_hair(desc):
    s = desc.hair_style.lower()
    if has(s, "bald", "shaved", "no hair"):
        return None
    if has(s, "afro"):
        return "afro01"
    if has(s, "braid", "plait"):
        return "braid01"
    if has(s, "ponytail", "pony tail"):
        return "ponytail01"
    if has(s, "long", "waist", "flowing", "past the shoulder"):
        return "long01"
    if has(s, "bob", "shoulder", "chin", "medium", "curl", "wave", "wavy"):
        return "bob01"
    if desc.female:
        return "bob01"
    if has(s, "spiky", "crop", "buzz", "military", "crew"):
        return "short04"
    return "short02"


def pick_skin(desc):
    age = desc.age
    stage = "young" if age < 30 else ("middleage" if age < 60 else "old")
    t = desc.skin.lower()
    race = "caucasian"
    if has(t, "african", "black skin", "dark brown skin", "ebony"):
        race = "african"
    elif re.search(r"\basian\b", t):
        race = "asian"
    sex = "female" if desc.female else "male"
    name = "%s_%s_%s" % (stage, race, sex)
    return name


def pick_eyes(desc):
    c = parse_colour(re.split(r"[(;,]", desc.eyes)[0])
    if c is None:
        return "brown", None
    best = min(EYE_MATERIALS, key=lambda k: sum((EYE_MATERIALS[k][i] - c[i]) ** 2 for i in range(3)))
    dist = sum((EYE_MATERIALS[best][i] - c[i]) ** 2 for i in range(3)) ** 0.5
    return best, (c if dist > 0.35 else None)


def skin_tint(desc):
    """(target_srgb, mix) for non-default skin tones, else None."""
    t = desc.skin.lower()
    words = set(re.findall(r"[a-z]+", t))
    if words & HUE_SKIN_WORDS:
        return parse_colour(re.split(r"[(;]", t)[0]), 0.92  # headline colour only, remarks in brackets are detail
    if has(t, "tanned", "bronzed", "sun-", "weathered", "leathery", "tan "):
        return (0.6, 0.36, 0.22), 0.68  # the default skin read pale at 0.45; texture detail survives at 0.68
    if has(t, "olive"):
        return (0.68, 0.52, 0.34), 0.5
    return None


# --------------------------------------------------------------------------------------
# Scene assembly
# --------------------------------------------------------------------------------------

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def build(desc, out_dir):
    clear_scene()
    scene = bpy.context.scene
    basemesh, hmacro = create_human_with_height(desc)
    modifier = basemesh.modifiers.new("Subdivision", "SUBSURF")
    modifier.levels = 0
    modifier.render_levels = 1
    # rig first so every asset is weighted against it on load
    rig = HumanService.add_builtin_rig(basemesh, "game_engine")
    if desc.body_fit and os.path.exists(desc.body_fit):
        # reshape the body to measured proportions, then place the real rig on the new shape
        import fit_shape
        with open(desc.body_fit) as f:
            fit = json.load(f)
        fit["_dir"] = os.path.dirname(desc.body_fit)
        fit_shape.apply_fit(basemesh, rig, fit, log)
        fit_shape.remove_rig(basemesh, rig)
        rig = HumanService.add_builtin_rig(basemesh, "game_engine")
        log("body fit:", desc.body_fit)
    rig.name = "Human.rig"
    height = basemesh.dimensions.z
    log("body", basemesh.name, "verts", len(basemesh.data.vertices), "height", round(height, 3))

    assets = {}
    brow_name = "eyebrow004" if desc.female else "eyebrow001"
    lash_name = "eyelashes02" if desc.female else "eyelashes01"
    eye_mat, eye_recolour = pick_eyes(desc)
    for kind, name in (("eyes", "high-poly"), ("eyebrows", brow_name), ("eyelashes", lash_name),
                       ("teeth", "teeth_base"), ("tongue", "tongue01")):
        assets[kind] = add_asset(basemesh, kind, name)
    hair_name = pick_hair(desc)
    if hair_name:
        assets["hair"] = add_asset(basemesh, "hair", hair_name)
    log("assets:", {k: v[0].name for k, v in assets.items()})

    # --- skin (Enhanced SSS for Cycles) + tint ---
    skin_name = pick_skin(desc)
    skin_path = asset_path(skin_name + ".mhmat", "skins")
    HumanService.set_character_skin(skin_path, basemesh, skin_type="ENHANCED_SSS", material_instances=False)
    skin_mat = basemesh.data.materials[0]
    group = next(n for n in skin_mat.node_tree.nodes if n.bl_idname == "ShaderNodeGroup")
    dnode = group.node_tree.nodes["DiffuseTexture"]
    skin_img = dnode.image
    tint = skin_tint(desc)
    if tint and tint[0]:
        skin_img = tint_image(skin_img, tint[0], mix=tint[1], name="skin_tinted", contrast=0.85)
        dnode.image = skin_img
    # matte skin: no clearcoat sheen and subtle subsurface so the face does not read as wax
    for sock, val in (("Roughness", 0.55), ("SSS strength", 0.25), ("SSS radius scale", 0.06),
                      ("Clearcoat", 0.0), ("Pore strength", 0.5)):
        if sock in group.inputs:
            group.inputs[sock].default_value = val
    # roughness varies across the skin (oilier T-zone and cheeks, drier elsewhere) instead of one uniform value
    if "Roughness" in group.inputs:
        nt = skin_mat.node_tree
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 18.0
        noise.inputs["Detail"].default_value = 6.0
        rng = nt.nodes.new("ShaderNodeMapRange")
        rng.inputs["To Min"].default_value = 0.42
        rng.inputs["To Max"].default_value = 0.72
        nt.links.new(noise.outputs["Fac"], rng.inputs["Value"])
        nt.links.new(rng.outputs["Result"], group.inputs["Roughness"])
    log("skin", skin_name, "tint", tint)

    # --- material for assets ---
    hair_col = parse_colour(desc.hair_colour_text) or (0.2, 0.12, 0.07)
    for kind, (obj, mh, path) in assets.items():
        info = parse_mhmat(mh.material)
        diff = load_image(info["diffuseTexture"]) if "diffuseTexture" in info else None
        if kind == "hair":
            # capped ratio keeps pale texture patches (the crown) from washing out to white
            img = tint_image(diff, hair_col, mix=0.97, name="hair_tex", contrast=0.8, gain=1.0, max_ratio=1.6)
            mat = principled_material("hair", image=img, alpha=True, roughness=0.6, specular=0.12, colour=hair_col)
            smooth_mesh(obj, iterations=2, factor=0.35)
        elif kind == "eyebrows":
            col = tuple(v * 0.8 for v in hair_col)
            img = tint_image(diff, col, mix=0.97, name="brow_tex", gain=1.0)
            mat = principled_material("eyebrows", image=img, alpha=True, roughness=0.6, colour=col)
        elif kind == "eyelashes":
            col = tuple(v * 0.5 for v in hair_col)
            img = tint_image(diff, col, mix=0.97, name="lash_tex", gain=0.8)
            mat = principled_material("eyelashes", image=img, alpha=True, roughness=0.6, colour=col)
        elif kind == "eyes":
            eye_info = parse_mhmat(asset_path(eye_mat + ".mhmat", "eyes"))
            img = load_image(eye_info["diffuseTexture"])
            if eye_recolour:
                img = tint_image(img, eye_recolour, mix=0.7, name="eye_tex")
            mat = principled_material("eyes", image=img, alpha=True, roughness=0.1, specular=0.8)  # cornea shell is alpha 0 in the texture
            mat.node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 0.35
            mat.node_tree.nodes["Principled BSDF"].inputs["Coat Roughness"].default_value = 0.05
        elif kind == "teeth":
            # enamel: slightly rough, ivory, with some light scattering inside; at roughness 0.25 the teeth read as metal
            # grey, matte teeth read as dead or metal; real enamel is warm off-white, glossy and slightly translucent
            mat = principled_material("teeth", image=diff, roughness=0.22, specular=0.5, colour=(0.93, 0.89, 0.8))
            tb = mat.node_tree.nodes["Principled BSDF"]
            tb.inputs["Subsurface Weight"].default_value = 0.25
            tb.inputs["Subsurface Radius"].default_value = (0.4, 0.3, 0.2)
            tb.inputs["Subsurface Scale"].default_value = 0.003
        else:
            mat = principled_material("tongue", image=diff, roughness=0.45, colour=(0.7, 0.3, 0.3))
        set_single_material(obj, mat)

    # --- clothes ---
    outfit = add_outfit(desc, basemesh, rig, height)
    if has(desc.clothing, "tight", "close-fitting", "close fitting", "fitted", "clings", "snug"):
        for o in outfit:
            if o.get("role") == "top" and not any(k in o.name.lower() for k in ("belt", "buckle")):
                cling_garment(o, basemesh, rig, offset=0.005, log_fn=log)
    # skin under large garments (shirts, trousers, skirts, tops, shoes) can only poke through, so it goes
    garments = [o for o in bpy.data.objects if o.type == "MESH" and o.parent == rig and o is not basemesh
                and len(o.data.vertices) >= 300 and not any(k in o.name.lower() for k in (
                    "hair", "short0", "long0", "bob", "ponytail", "eyebrow", "eyelash", "teeth", "tongue", "high-poly",
                    "eye", "belt", "buckle", "emblem", "gem", "ornament", "stud", "dagger", "circlet", "armlet", "cuff"))]
    log("hidden under clothes: %d skin vertices" % hide_body_under(basemesh, garments, log_fn=log))

    # --- face shape keys ---
    key_names = add_face_keys(basemesh)
    jaw_sel, mouth_c = mouth_jaw_selection(basemesh)
    for kind in ("eyebrows", "eyelashes"):
        obj, mh, _ = assets[kind]
        add_accessory_face_keys(basemesh, obj, mh, key_names)
    for kind, wt in (("teeth", 1.0), ("tongue", 0.85)):
        obj, mh, _ = assets[kind]
        z = mesh_co(obj)[:, 2]
        lower = teeth_lower_mask(obj) if kind == "teeth" else np.ones(len(z))
        add_accessory_face_keys(basemesh, obj, mh, key_names, jaw_follow=(jaw_sel, lower, wt))
    if desc.face_texture and os.path.exists(desc.face_texture):
        # the painted texture already carries the tint, makeup and lips it was projected over; load it as is
        face_img = bpy.data.images.load(desc.face_texture)
        face_img.pack()
        skin_img.pixels.foreach_set(np.array(face_img.pixels[:], np.float32))
        skin_img.pack()
        log("face texture:", desc.face_texture)
    elif desc.makeup:
        apply_makeup(desc, basemesh, skin_img,
                     teeth_co=mesh_co(assets["teeth"][0].data.shape_keys.key_blocks["Basis"]))
    if desc.rest_expression:
        bake_rest_expression([basemesh] + [assets[k][0] for k in ("eyebrows", "eyelashes", "teeth", "tongue")],
                             desc.rest_expression)
    all_keys = [k.name for k in basemesh.data.shape_keys.key_blocks if k.name != "Basis" and not k.name.startswith("$md")]
    log("SHAPE KEYS (%d):" % len(all_keys), ", ".join(all_keys))

    if desc.hair_strands and "hair" in assets:
        # real strands over the skin the MPFB hair covers; the shell itself is dropped
        import hair_strands
        if desc.hair_strands.get("on_shell"):
            hair_strands.grow_on_shell(basemesh, rig, assets["hair"][0], desc.hair_strands, log)
        else:
            hair_strands.grow(basemesh, rig, assets["hair"][0], desc.hair_strands, log)
            shell = assets.pop("hair")[0]
            bpy.data.objects.remove(shell, do_unlink=True)

    # --- pose ---
    if not desc.female:
        anchor_chest_to_ribs(basemesh, rig)
    configure_skinning(rig, basemesh)
    props = pose_character(desc, rig) or []
    clear_trims_after_pose(rig)
    drape_skirts(basemesh, rig, props, log_fn=log)
    built = dict(basemesh=basemesh, rig=rig, assets=assets, outfit=outfit, keys=all_keys, height=height,
                 skin_img=skin_img, props=props)
    check_pose(desc, built, out_dir)
    return built


# crossed arms touch on purpose: forearm on forearm, hands on the other arm. A few crossing faces is contact; more is
# sinking in.
CROSSED_TOUCH = {pair: 30 for pair in (
    ("forearm_l", "forearm_r"), ("forearm_l", "torso"), ("forearm_r", "torso"), ("hand_l", "upperarm_r"),
    ("hand_r", "upperarm_l"), ("hand_l", "torso"), ("hand_r", "torso"), ("hand_l", "forearm_r"), ("hand_r", "forearm_l"))}


def despike(bm, factor=3.0, rounds=20):
    """Cloth caught between two colliders (here, between crossing legs) can fling a few vertices far out. Move any
    vertex whose mean edge length is over `factor` times the mesh median to the average of its neighbours,
    repeatedly, so a spike collapses back into the surface. Returns the number of moves."""
    moved = 0
    for _ in range(rounds):
        bm.verts.ensure_lookup_table()
        lens = np.array([np.mean([e.calc_length() for e in v.link_edges]) if v.link_edges else 0.0 for v in bm.verts])
        med = float(np.median(lens[lens > 0]))
        bad = [v for v, l in zip(bm.verts, lens) if l > factor * med]
        if not bad:
            break
        for v in bad:
            nb = [e.other_vert(v).co for e in v.link_edges]
            v.co = sum(nb, Vector()) / len(nb)
        moved += len(bad)
    return moved


def drape_skirts(basemesh, rig, props, move=45, settle=30, wind_strength=3.0, log_fn=None):
    """Drape each skirt marked for cloth with Blender's cloth solver, then freeze it as a static mesh parented to the
    pelvis. The rig is animated from the standing rest pose to the final pose over `move` frames and held for
    `settle` more, so the cloth follows the legs as they cross and never starts inside the body (starting from the
    posed tube flung vertices metres away). The body collides through a Collision modifier right after its
    Armature modifier (before the Mask that hides covered skin); furniture collides only once the body has arrived."""
    skirts = [o for o in bpy.data.objects if o.type == "MESH" and o.get("drape")]
    if not skirts:
        return
    scene = bpy.context.scene
    f_end = 1 + move + settle
    # keyframe rest -> final pose
    final_mw = rig.matrix_world.copy()
    final = {pb.name: pb.matrix_basis.copy() for pb in rig.pose.bones}
    rig.animation_data_clear()
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"
    def key_pose(frame, basis, mw):
        rig.matrix_world = mw
        rig.keyframe_insert("location", frame=frame)
        rig.keyframe_insert("rotation_euler", frame=frame)
        for pb in rig.pose.bones:
            pb.matrix_basis = basis.get(pb.name, Matrix.Identity(4))
            for path in ("location", "rotation_quaternion", "scale"):
                pb.keyframe_insert(path, frame=frame)
    rig.rotation_mode = "XYZ"
    key_pose(1, {}, Matrix.Identity(4))
    key_pose(1 + move, final, final_mw)
    # body collision on the armature-deformed, unmasked mesh
    coll = basemesh.modifiers.new("drape_collision", "COLLISION")
    names = [m.name for m in basemesh.modifiers]
    arm_i = next(i for i, m in enumerate(basemesh.modifiers) if m.type == "ARMATURE")
    basemesh.modifiers.move(names.index("drape_collision"), arm_i + 1)
    basemesh.collision.thickness_outer = 0.004
    basemesh.collision.cloth_friction = 6.0
    added = []
    for p in props:
        if p.type != "MESH":
            continue
        p.modifiers.new("drape_collision", "COLLISION")
        added.append(p)
        p.collision.thickness_outer = 0.004
        p.collision.cloth_friction = 8.0
        p.collision.use = False
        p.collision.keyframe_insert("use", frame=1)
        p.collision.use = True
        p.collision.keyframe_insert("use", frame=1 + move)
    for sk in skirts:
        cl = sk.modifiers.new("cloth", "CLOTH")
        st = cl.settings
        st.quality = 8
        st.mass = 0.15
        st.tension_stiffness = 12
        st.compression_stiffness = 12
        st.shear_stiffness = 5
        st.bending_stiffness = 2.0  # satin: long soft folds; 0.3 crumpled like paper
        st.air_damping = 2.0
        st.vertex_group_mass = "cloth_pin"
        cs = cl.collision_settings
        cs.distance_min = 0.004
        cs.collision_quality = 4
        cs.use_self_collision = True
        cs.self_distance_min = 0.003
        cl.point_cache.frame_start = 1
        cl.point_cache.frame_end = f_end
    # a light wind toward the feet during the settle sweeps the satin back along the legs, as in the concept,
    # instead of letting it fall forward over the console and the hand resting on it
    feet = (rig.matrix_world @ rig.pose.bones["foot_l"].head) if True else None
    hips = rig.matrix_world @ rig.pose.bones["pelvis"].head
    wind_dir = (feet - hips)
    wind_dir.z = 0
    bpy.ops.object.effector_add(type="WIND", location=(0, 0, 0))
    wind = bpy.context.active_object
    wind.name = "_drape_wind"
    wind.field.strength = 0.0
    wind.field.keyframe_insert("strength", frame=1 + move)
    wind.field.strength = wind_strength
    wind.field.keyframe_insert("strength", frame=1 + move + 5)
    wind.rotation_euler = Vector((0, 0, 1)).rotation_difference(wind_dir.normalized()).to_euler()
    for f in range(1, f_end + 1):
        scene.frame_set(f)
        if log_fn and f % 15 == 0:
            log_fn("drape frame %d of %d" % (f, f_end))
    dg = bpy.context.evaluated_depsgraph_get()
    results = {}
    for sk in skirts:
        me = bpy.data.meshes.new_from_object(sk.evaluated_get(dg))
        me.transform(sk.matrix_world)
        results[sk.name] = me
    bpy.data.objects.remove(wind, do_unlink=True)
    # back to a static final pose
    rig.animation_data_clear()
    rig.matrix_world = final_mw
    for pb in rig.pose.bones:
        pb.matrix_basis = final[pb.name]
    for p in added:
        p.animation_data_clear()
        p.modifiers.remove(p.modifiers["drape_collision"])
    basemesh.modifiers.remove(basemesh.modifiers["drape_collision"])
    scene.frame_set(1)
    for sk in skirts:
        bm = bmesh.new()
        bm.from_mesh(results[sk.name])
        fixed = despike(bm)
        if log_fn and fixed:
            log_fn("drape %s: pulled back %d stray vertices" % (sk.name, fixed))
        bmesh.ops.solidify(bm, geom=list(bm.faces), thickness=0.004)
        bm.normal_update()
        for m in list(sk.modifiers):
            sk.modifiers.remove(m)
        for g in list(sk.vertex_groups):
            sk.vertex_groups.remove(g)
        sk.parent = None
        sk.matrix_world = Matrix.Identity(4)
        bm.to_mesh(sk.data)
        bm.free()
        sk.data.update()
        sk.parent = rig
        sk.parent_type = "BONE"
        sk.parent_bone = "pelvis"
        sk.matrix_parent_inverse = (rig.matrix_world @ rig.pose.bones["pelvis"].matrix
                                    @ Matrix.Translation((0, rig.pose.bones["pelvis"].length, 0))).inverted()
        sk.modifiers.new("smooth", "SUBSURF").levels = 1
        sk["draped"] = True
        if log_fn:
            log_fn("drape %s: %d frames of cloth, %d vertices" % (sk.name, f_end, len(sk.data.vertices)))
    bpy.context.view_layer.update()


def clear_trims_after_pose(rig, clearance=0.0015):
    """Rigid trims that sit on cloth (badges) must stay on top of it in the final pose. Posing moves the cloth under a
    rigidly bound trim by a few millimetres, so measure, after posing, how far the cloth rises above each trim vertex
    along the trim's facing direction and push the trim out by the worst case plus `clearance`."""
    trims = [o for o in bpy.data.objects if o.type == "MESH" and o.parent == rig and "emblem" in o.name]
    if not trims:
        return
    cloth = [o for o in bpy.data.objects if o.type == "MESH" and o.parent == rig and "casualsuit" in o.name
             or o.name.endswith(".bandeau") or o.name.endswith(".shirt")]
    trees = []
    for c in cloth:
        cbm = pose_check.posed_bmesh(c)
        trees.append(BVHTree.FromBMesh(cbm))
        cbm.free()
    rim = max(trims, key=lambda o: o.dimensions.length)  # the widest trim meets the cloth first
    for _ in range(3):
        worst = -1.0  # height of the cloth above the trim, worst vertex (negative: cloth below)
        tbm = pose_check.posed_bmesh(rim)
        tbm.normal_update()
        facing = sum((f.normal for f in tbm.faces), Vector()).normalized()
        for v in tbm.verts:
            for t in trees:
                # look back from just in front of the badge toward the body: a hit in front of the vertex is cloth over it
                hit = t.ray_cast(v.co + facing * 0.02, -facing, 0.02)
                if hit[0] is not None:
                    worst = max(worst, (hit[0] - v.co).dot(facing))
        tbm.free()
        if worst <= -clearance:
            break
        shift = worst + clearance  # move until the cloth is `clearance` below the lowest point of the trim
        for o in trims:
            mw = o.matrix_world.inverted().to_3x3()
            d = mw @ (facing * shift)
            for v in o.data.vertices:
                v.co += d
            o.data.update()
        _update()
        log("trims lifted %.1f mm off the posed cloth" % (shift * 1000))


def pose_character(desc, rig):
    p = desc.pose.lower()
    rig.rotation_mode = "XYZ"
    rig.rotation_euler = (0, 0, 0)
    _update()
    lying = has(p, "reclin", "lying", "lounging", "lies ", "laid")
    if has(p, "cross") and has(p, "arm"):
        pose_legs_standing(rig, apart=3.0)
        apply_natural_asymmetry(rig, tilt=0.3)  # the full spine turn read as "twisted" on the Commander
        pose_rig.set_hinge_limits(rig)
        body = next(o for o in bpy.data.objects if o.type == "MESH" and o.parent == rig and o.vertex_groups.get("body"))
        # level 15 barely counted against the other terms (hundreds to thousands): the forearms hung at an angle.
        # 600 stacks them nearly flat across the lower chest, as in the concept; 11 cm reach tucks the hands
        # the optimiser's random starts can settle with a forearm in the torso: try seeds until the check passes
        regions = pose_check.vertex_regions(body)
        if desc.fold.get("concept"):
            # arm directions measured on the concept image (tools/concept_pose.py), laid onto this rig's own bone
            # lengths: guessed elbow and wrist offsets kept giving folds that passed the checker but did not look
            # like the concept
            cp = json.load(open(os.path.join(desc.base_dir, desc.fold["concept"])))
            ea, wa = {}, {}
            for s in "lr":
                lu = (pose_rig.bone_world(rig, f"upperarm_{s}", "tail") - pose_rig.bone_world(rig, f"upperarm_{s}")).length
                lf = (pose_rig.bone_world(rig, f"lowerarm_{s}", "tail") - pose_rig.bone_world(rig, f"lowerarm_{s}")).length
                e = np.array(cp[s]["elbow"], float)
                w = np.array(cp[s]["wrist"], float)
                eu = e / np.linalg.norm(e)
                fu = (w - e) / np.linalg.norm(w - e)
                ea[s] = list(eu * lu)
                wa[s] = list(eu * lu + fu * lf)
                log("concept arm %s: elbow %s wrist %s (m from shoulder: out, forward, down)" % (
                    s, np.round(ea[s], 3), np.round(wa[s], 3)))
            desc.fold["elbow_at"], desc.fold["wrist_at"] = ea, wa
        for seed in (3, 5, 7, 11, 13, 17):
            pose_rig.fold_arms(rig, body, regions, log=lambda *a: log(*a), level=desc.fold.get("level", 600.0), sym=30.0,
                               reach=desc.fold.get("reach", 0.11), height=desc.fold.get("height", 0.24), seed=seed,
                               hang=desc.fold.get("hang", 0.0), hug=desc.fold.get("hug", 30.0),
                               hug_gap=desc.fold.get("hug_gap", 0.06), elbow_fwd=desc.fold.get("elbow_fwd", 0.07),
                               elbow_at=desc.fold.get("elbow_at"), anchor=desc.fold.get("anchor", 0.0),
                               overlap=desc.fold.get("overlap", 0.0), wrist_at=desc.fold.get("wrist_at"),
                               anchor_axes=desc.fold.get("anchor_axes", (1.0, 1.0, 1.0)))
            for side in "lr":
                pose_rig.settle_grip(rig, body, side, CROSSED_TOUCH, log=lambda *a: log(*a))
            _update()
            rep = pose_check.check(body, [], [], touch=CROSSED_TOUCH)
            log("fold seed %d: %s" % (seed, "pass" if rep["ok"] else pose_check.short(rep)))
            if rep["ok"]:
                break
    elif lying:
        return pose_reclining_on_couch(desc, rig)
    else:
        pose_relaxed(rig)
        pose_legs_standing(rig, apart=2.0)
        apply_natural_asymmetry(rig)
    _update()
    return []


# --------------------------------------------------------------------------------------
# Reclining on a couch, solved by joints against real props
# --------------------------------------------------------------------------------------

RESTING = ("torso", "thigh_l", "thigh_r", "calf_l", "calf_r", "foot_l", "foot_r")


def body_points(body):
    """World-space posed body vertices (armature only) and their anatomical regions."""
    bm = pose_check.posed_bmesh(body)
    co = np.array([v.co[:] for v in bm.verts])
    bm.free()
    return co


def make_prop(name, obj, rgb, allowed, roughness=0.6, sheen=0.0, metallic=0.0):
    obj.name = name
    obj["pose_prop"] = 1
    obj["pose_prop_allowed"] = allowed
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = roughness
    b.inputs["Metallic"].default_value = metallic
    if sheen:
        b.inputs["Sheen Weight"].default_value = sheen
        b.inputs["Sheen Tint"].default_value = (0.8, 0.6, 1.0, 1)
    obj.data.materials.append(m)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def box_prop(name, lo, hi, rgb, allowed, bevel=0.0, **mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=[(a + b) / 2 for a, b in zip(lo, hi)])
    o = bpy.context.active_object
    o.scale = [b - a for a, b in zip(lo, hi)]
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        m = o.modifiers.new("bevel", "BEVEL")
        m.width, m.segments, m.limit_method = bevel, 6, "NONE"
    return make_prop(name, o, rgb, allowed, **mat)


def join_props(name, objs):
    """Join prop pieces (each already a make_prop with its own material) into one object called `name`."""
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.convert(target="MESH")  # apply bevels before joining
    bpy.ops.object.join()
    o = bpy.context.active_object
    o.name = name
    return o


def couch_props(rgb, elbow, arm_top, x0=-0.3, x1=1.8, y0=-0.2, y1=0.5):
    """Channel-tufted velvet couch in the plate's style: a row of rounded seat cushions on a gold-trimmed plinth,
    a segmented back behind the body and a raised cushioned end under the propping elbow. The seat top stays at
    z=0 (the body is grounded there); `couch` and `couch_arm` keep their names for the pose contacts."""
    allowed = ",".join(RESTING)
    gold = dict(roughness=0.3, metallic=1.0)
    gold_rgb = (0.8, 0.55, 0.15)
    pieces = []
    n = 6
    w = (x1 - x0) / n
    for i in range(n):
        pieces.append(box_prop("seat%d" % i, (x0 + i * w + 0.004, y0, -0.16), (x0 + (i + 1) * w - 0.004, y1, 0.0), rgb,
                               allowed, bevel=0.05, roughness=0.85))
    pieces.append(box_prop("plinth", (x0 - 0.02, y0 - 0.02, -0.34), (x1 + 0.02, y1 + 0.02, -0.15), rgb, "",
                           bevel=0.02, roughness=0.8))
    couch = join_props("couch", pieces)
    couch["pose_prop_allowed"] = allowed
    trim = join_props("couch_trim", [
        box_prop("trim_top", (x0 - 0.03, y0 - 0.035, -0.17), (x1 + 0.03, y0 - 0.01, -0.145), gold_rgb, "", **gold),
        box_prop("trim_toe", (x0 - 0.03, y0 - 0.035, -0.345), (x1 + 0.03, y0 - 0.01, -0.32), gold_rgb, "", **gold)])
    backs = [box_prop("back%d" % i, (x0 + i * w + 0.006, y1 - 0.02, -0.02), (x0 + (i + 1) * w - 0.006, y1 + 0.16, 0.34),
                      rgb, "", bevel=0.06, roughness=0.85) for i in range(n)]
    back = join_props("couch_back", backs)
    arm = box_prop("couch_arm", (elbow.x - 0.14, elbow.y - 0.06, -0.01), (elbow.x + 0.32, 0.5, arm_top), rgb,
                   "forearm_l,upperarm_l,torso", bevel=0.06, roughness=0.85)
    arm_trim = box_prop("couch_arm_trim", (elbow.x - 0.15, elbow.y - 0.075, arm_top - 0.12),
                        (elbow.x + 0.33, elbow.y - 0.055, arm_top - 0.1), gold_rgb, "", **gold)
    return [couch, trim, back, arm, arm_trim]


def console_prop(centre, radius, top_z):
    """Round console table: dark glossy top with a gold rim and a ring of glowing keys on its front half."""
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=radius, depth=0.05, location=(centre[0], centre[1], top_z - 0.025))
    top = make_prop("console", bpy.context.active_object, (0.02, 0.02, 0.025), "hand_l,hand_r,forearm_l,forearm_r",
                    roughness=0.65)  # glossier tops sparkle with EEVEE shadow and reflection noise
    bev = top.modifiers.new("bevel", "BEVEL")
    bev.width, bev.segments, bev.limit_method = 0.01, 4, "NONE"
    bpy.ops.mesh.primitive_torus_add(major_radius=radius, minor_radius=0.012, location=(centre[0], centre[1], top_z - 0.01))
    make_prop("console_rim", bpy.context.active_object, (0.8, 0.55, 0.15), "", roughness=0.3, metallic=1.0)
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=radius * 0.85, depth=0.35,
                                        location=(centre[0], centre[1], top_z - 0.05 - 0.175))
    make_prop("console_base", bpy.context.active_object, (0.08, 0.015, 0.13), "", roughness=0.8)
    bands = []
    for zz in (top_z - 0.075, top_z - 0.385):
        bpy.ops.mesh.primitive_torus_add(major_radius=radius * 0.85, minor_radius=0.014, location=(centre[0], centre[1], zz))
        bands.append(make_prop("console_band", bpy.context.active_object, (0.8, 0.55, 0.15), "", roughness=0.3,
                               metallic=1.0))
    keys = []
    cols = [(1.0, 0.1, 0.05), (0.1, 1.0, 0.2), (1.0, 0.75, 0.1), (0.3, 0.6, 1.0), (1.0, 1.0, 0.9)]
    for i in range(14):
        a = math.radians(200 + i * (140 / 13))  # the front half, toward the camera (-Y)
        r = radius * 0.72
        bpy.ops.mesh.primitive_cube_add(size=1, location=(centre[0] + r * math.cos(a), centre[1] + r * math.sin(a), top_z + 0.003))
        k = bpy.context.active_object
        k.scale = (0.045, 0.03, 0.006)
        k.rotation_euler = (0, 0, a + math.pi / 2)
        km = bpy.data.materials.new(f"key{i}")
        km.use_nodes = True
        kb = km.node_tree.nodes["Principled BSDF"]
        col = cols[i % len(cols)]
        kb.inputs["Base Color"].default_value = (*col, 1)
        kb.inputs["Emission Color"].default_value = (*col, 1)
        kb.inputs["Emission Strength"].default_value = 1.5
        k.data.materials.append(km)
        k.name = f"console_key{i}"
        keys.append(k)
    return [top] + [bpy.data.objects["console_rim"], bpy.data.objects["console_base"]] + bands + keys


def pose_reclining_on_couch(desc, rig, prop_deg=65.0, lean_deg=8.0):
    """The Syreen pose from the sprite: lying on her left side with the chest raised toward the viewer, propped on
    the left elbow on the raised end of a couch, left forearm lying forward, right arm reaching across the front of
    the body, both hands on a round console. The trunk is oriented by explicit rotations; each arm is solved with
    two-bone IK (hinge limits, a pole target choosing which way the elbow points), hands are laid on the console
    with the wrist kept in range and the fingers settled onto the surface. Props are built to the contacts.
    Returns the prop objects; pose_check.py runs afterwards."""
    body = next(o for o in bpy.data.objects if o.type == "MESH" and o.vertex_groups.get("body")
                and any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers))
    pose_rig.reset(rig)
    rig.location = (0, 0, 0)
    lay_on_side(rig)
    P = rig.pose.bones
    for n in ("spine_01", "spine_02", "spine_03"):
        rotate_bone(rig, n, (0, 1, 0), -prop_deg / 3)  # sideways bend: sit up on the elbow
    pose_rig.local_rotate(rig, "spine_02", "X", lean_deg)  # lean toward the console
    pose_rig.local_rotate(rig, "spine_03", "X", lean_deg)
    pose_rig.local_rotate(rig, "clavicle_r", "X", 20)  # right shoulder comes forward for the reach
    # legs crossed: the lower (left) leg lies nearly straight; the upper (right) leg is solved by IK so its knee rises
    # forward and its shin crosses in front of the lower shin to a foot resting in front of it. Typed directions for
    # the upper leg either stacked the legs or drove one foot into the other.
    aim_bone(rig, "thigh_l", rig_dir(-0.97, -0.08, 0.0))
    aim_bone(rig, "calf_l", rig_dir(-0.97, 0.12, -0.02))
    aim_bone(rig, "foot_l", rig_dir(-0.8, 0.15, -0.55))
    _update()
    pose_rig.set_hinge_limits(rig)
    ank = pose_rig.bone_world(rig, "calf_l", "tail")
    tgt = ank + Vector((0.08, -0.15, -0.02))
    pole = (pose_rig.bone_world(rig, "thigh_r") + tgt) / 2 + Vector((0.0, -0.25, 0.45))
    err, knee = pose_rig.solve_limb(rig, "calf_r", tgt, pole)
    aim_bone(rig, "foot_r", rig_dir(-0.6, -0.35, -0.7))
    log("crossed legs: ankle reach error %.3f m, knee %.0f deg" % (err, knee))
    if "neck_01" in P:
        aim_bone(rig, "neck_01", rig_dir(0.0, -0.12, 1.0))
    aim_bone(rig, "head", rig_dir(-0.02, -0.1, 1.0))

    # ground on what rests on the couch; the arms come later and must not decide the height
    reg = np.array([r or "" for r in pose_check.vertex_regions(body)])
    co = body_points(body)
    rig.location.z -= float(co[np.isin(reg, RESTING), 2].min())
    _update()
    co = body_points(body)
    front_y = float(co[reg == "torso", 1].min())
    sh_l, sh_r = pose_rig.bone_world(rig, "upperarm_l"), pose_rig.bone_world(rig, "upperarm_r")

    pose_rig.set_hinge_limits(rig)
    # left arm props the body: elbow under the shoulder, forearm lying forward and a little toward the feet
    elbow_t = sh_l + Vector((-0.03, -0.06, -0.97 * P["upperarm_l"].length))
    tl = elbow_t + Vector((-0.30, -0.95, 0.0)).normalized() * P["lowerarm_l"].length
    el = pose_rig.solve_limb(rig, "lowerarm_l", tl, sh_l + Vector((0.0, 0.15, -1.0)))
    wl = pose_rig.place_hand(rig, "hand_l", (-0.35, -0.94, 0.0))
    pose_rig.relax_fingers(rig, "l")
    pose_rig.settle_thumb(rig, "l")
    elbow = pose_rig.bone_world(rig, "lowerarm_l")
    co = body_points(body)
    arm_top = float(co[reg == "forearm_l", 2].min())
    z_top = min(arm_top, float(co[reg == "hand_l", 2].min()))
    fl = pose_rig.rest_fingers_on_plane(rig, "l", z_top)
    log("left arm: reach error %.3f m, elbow %.0f deg, wrist %s, console top %.3f, fingers %s"
        % (el[0], el[1] + 38, [round(a) for a in wl], z_top, fl))

    # right arm reaches across the front of the body; the hand is re-solved until it rests on the console
    tr = Vector((tl.x - 0.16, tl.y - 0.02, z_top + 0.03))
    pole_r = Vector((sh_r.x - 0.05, front_y - 0.7, sh_r.z))
    keep = [n for n in P.keys() if n.endswith("_r") and not n.startswith(("thigh", "calf", "foot", "ball", "clavicle"))]
    for it in range(6):
        saved = {n: P[n].matrix_basis.copy() for n in keep}
        er = pose_rig.solve_limb(rig, "lowerarm_r", tr, pole_r)
        wr = pose_rig.place_hand(rig, "hand_r", (0.25, -0.97, 0.0))
        pose_rig.relax_fingers(rig, "r")
        pose_rig.settle_thumb(rig, "r")
        fr = pose_rig.rest_fingers_on_plane(rig, "r", z_top)
        co = body_points(body)
        gap = float(co[reg == "hand_r", 2].min()) - z_top
        log("right arm iter %d: reach error %.3f m, elbow %.0f deg, wrist %s, gap %.3f, fingers %s"
            % (it, er[0], er[1] + 38, [round(a) for a in wr], gap, fr))
        if abs(gap) < 0.004:
            break
        tr = tr - Vector((0, 0, gap - 0.002))
        for n, m in saved.items():
            P[n].matrix_basis = m
        _update()

    # props built to the contacts: couch under the body, its raised end under the elbow, console under the hands
    # deep violet velvet without sheen: the glTF sheen survives export and, under the comm lights, washed the couch
    # out to a flat lilac even at weight 0.3
    couch_rgb = (0.05, 0.008, 0.09)
    props = couch_props(couch_rgb, elbow, arm_top)
    props += console_prop(((tl.x + tr.x) / 2, tl.y - 0.20), 0.34, z_top)
    _update()
    return props


def anchor_chest_to_ribs(body, rig, inner=0.10, outer=0.30, log_fn=None):
    """Move the front chest's skin weight from the arm and collarbone bones to the upper spine.

    MPFB weights much of the pectoral area to upperarm_* and clavicle_*, so folding the arms across the body dragged
    the chest skin inward and bunched it into two round mounds that read as breasts. A pectoral sits on the ribcage
    and only its outer edge, toward the armpit, follows the arm. Within `inner` m of the midline the arm bones lose
    all their weight; it returns smoothly by `outer` m. Tested on the Commander shirtless: 5/15 cm left a mound at the
    lower outer chest where the upper arm presses in; 10/30 cm gave a flat pectoral plate."""
    log_fn = log_fn or log
    names = {g.index: g.name for g in body.vertex_groups}
    spine = body.vertex_groups.get("spine_03") or body.vertex_groups.get("spine_02")
    if spine is None:
        return 0
    sh = rig.matrix_world @ rig.pose.bones["upperarm_l"].head
    neck = rig.matrix_world @ rig.pose.bones["neck_01"].head
    chest_y = (rig.matrix_world @ rig.pose.bones["spine_03"].head).y
    z_lo, z_hi = sh.z - 0.24, neck.z + 0.01
    arm_bones = ("upperarm_l", "upperarm_r", "clavicle_l", "clavicle_r", "upperarm_twist_01_l", "upperarm_twist_01_r")
    moved = 0
    for v in body.data.vertices:
        co = body.matrix_world @ v.co
        if co.y > chest_y or not (z_lo < co.z < z_hi):
            continue
        t = min(1.0, max(0.0, (abs(co.x) - inner) / (outer - inner)))
        keep = t * t * (3 - 2 * t)
        zt = min(1.0, (co.z - z_lo) / 0.06, (z_hi - co.z) / 0.04)  # fade at the band's top and bottom
        keep = 1 - (1 - keep) * max(0.0, zt)
        take = 0.0
        for g in v.groups:
            if names.get(g.group) in arm_bones and g.weight > 0:
                d = g.weight * (1 - keep)
                g.weight -= d
                take += d
        if take > 1e-4:
            spine.add([v.index], take + next((g.weight for g in v.groups if g.group == spine.index), 0.0), "REPLACE")
            moved += 1
    log_fn("chest anchored to the ribs: %d vertices lose arm weight" % moved)
    return moved


def configure_skinning(rig, body):
    """Dual-quaternion skinning (Preserve Volume) on every mesh bound to the rig, and a Corrective Smooth on the
    body's shoulder, elbow, chest and neck regions measured against the rest shape. Together they remove the
    pinched, squared-off shoulders of plain linear blend skinning in strong poses."""
    for o in bpy.data.objects:
        for m in o.modifiers:
            if m.type == "ARMATURE" and m.object == rig:
                m.use_deform_preserve_volume = True
    names = {g.index: g.name for g in body.vertex_groups}
    joints = {"clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r", "spine_02", "spine_03", "lowerarm_l",
              "lowerarm_r", "neck_01"}
    vg = body.vertex_groups.get("joint_smooth") or body.vertex_groups.new(name="joint_smooth")
    vg.add([v.index for v in body.data.vertices
            if any(names.get(g.group) in joints and g.weight > 0.05 for g in v.groups)], 1.0, "REPLACE")
    cs = body.modifiers.new("joint_smooth", "CORRECTIVE_SMOOTH")
    arm_i = next(i for i, m in enumerate(body.modifiers) if m.type == "ARMATURE")
    body.modifiers.move(len(body.modifiers) - 1, arm_i + 1)
    cs.vertex_group = "joint_smooth"
    cs.factor, cs.iterations, cs.smooth_type, cs.rest_source = 0.6, 6, "LENGTH_WEIGHTED", "ORCO"


def check_pose(desc, built, out_dir):
    """Run pose_check on the finished pose and write pose_check.json; a failed check stops the build."""
    contacts = []
    if any(o.name == "console" for o in built["props"]):
        contacts = [{"bone": "lowerarm_l", "object": "couch_arm", "max": 0.06},
                    {"bone": "middle_03_l", "at": "tail", "object": "console", "max": 0.02},
                    {"bone": "middle_03_r", "at": "tail", "object": "console", "max": 0.02}]
    touch = CROSSED_TOUCH if has(desc.pose.lower(), "cross") and has(desc.pose.lower(), "arm") else {}
    rep = pose_check.check(built["basemesh"], contacts, touch=touch)
    with open(os.path.join(out_dir, "pose_check.json"), "w") as f:
        json.dump(rep, f, indent=1)
    log("POSE_CHECK", "PASS" if rep["ok"] else "FAIL", pose_check.short(rep))
    if not rep["ok"] and not os.environ.get("BUILD_HUMAN_ALLOW_BAD_POSE"):
        raise SystemExit("pose check failed (interpenetration or missing contact); see pose_check.json")


def rig_dir(x, y, z):
    """World direction -> armature-local direction for a rig laid on its left side (lay_on_side: +90 deg about Y,
    so local +Z points to world +X and local +X points to world -Z)."""
    return (-z, y, x)


def ground_rig(rig):
    """Drop the laid-down rig so the lowest body/clothing vertex sits on z=0."""
    dg = bpy.context.evaluated_depsgraph_get()
    lowest = None
    for o in bpy.data.objects:
        if o.type != "MESH" or not any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers):
            continue
        ev = o.evaluated_get(dg)
        mw = o.matrix_world
        vg = o.vertex_groups.get("body")
        for v in ev.data.vertices:
            if vg is not None and all(g.group != vg.index for g in o.data.vertices[v.index].groups):
                continue  # helper geometry of the basemesh is cut from exports and renders
            z = (mw @ v.co).z
            lowest = z if lowest is None else min(lowest, z)
    if lowest is not None:
        rig.location.z -= lowest
        _update()
    log("grounded rig by", lowest)


def lay_on_side(rig):
    """Whole body on its left side, head toward +X, face toward -Y (the camera)."""
    rig.rotation_euler = (0, math.radians(90), 0)
    _update()


# --------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------

def body_helper_cut(obj):
    """Delete helper geometry (everything not in the 'body' group) from a baked copy."""
    vg = obj.vertex_groups.get("body")
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    deform = bm.verts.layers.deform.verify()
    kill = [v for v in bm.verts if vg.index not in v[deform]]
    bmesh.ops.delete(bm, geom=kill, context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()


def bake_posed_copy(obj, depsgraph_fn):
    """Posed, modifier-evaluated copy of obj keeping shape keys (value 0) with the pose baked in."""
    saved_mods = {}
    # a garment clung 5 mm to the skin keeps its Subdivision (its coarse cage would cut into the shoulders); other
    # clothes stay unsubdivided, since subdividing pulls a waistband's edge down and shows skin under the belt
    keep = ("ARMATURE", "CORRECTIVE_SMOOTH", "SUBSURF") if obj.get("clung") else ("ARMATURE", "CORRECTIVE_SMOOTH")
    for m in obj.modifiers:
        saved_mods[m.name] = m.show_viewport
        if m.type not in keep:  # the others keep the vertex count, so the shape-key bake stays aligned
            m.show_viewport = False
        elif m.type == "SUBSURF" and m.levels < m.render_levels:  # MPFB sets viewport level 0, render level 1
            saved_mods["_subsurf_levels"] = (m, m.levels)
            m.levels = m.render_levels
    keys = obj.data.shape_keys.key_blocks if obj.data.shape_keys else None
    values = {}
    if keys:
        for k in keys:
            values[k.name] = k.value
            k.value = 0.0 if k.name != "Basis" else k.value

    def evaluated():
        dg = depsgraph_fn()
        ev = obj.evaluated_get(dg)
        return np.array([obj.matrix_world @ v.co for v in ev.data.vertices], dtype=np.float64)

    # macro keys stay on (they define the body); face keys are measured one at a time
    # macro keys and the body/face fit ("fit") define the shape and stay on; the fit key was once zeroed with the
    # face keys, so every glb shipped the unfitted MPFB body and face under clothes made for the fitted one
    def structural(k):
        return k.name.startswith("$md") or k.name == "fit" or k.name.startswith("fit_")
    macro = [k for k in keys if structural(k)] if keys else []
    for k in macro:
        k.value = values[k.name]
    _update()
    dg = depsgraph_fn()
    ev = obj.evaluated_get(dg)
    mesh = bpy.data.meshes.new_from_object(ev)
    mesh.transform(obj.matrix_world)
    base = evaluated()
    new = bpy.data.objects.new(obj.name + ".export", mesh)
    for g in obj.vertex_groups:
        new.vertex_groups.new(name=g.name)
    face_keys = [k for k in keys if k.name != "Basis" and not structural(k)] if keys else []
    deltas = {}
    for k in face_keys:
        k.value = 1.0
        _update()
        deltas[k.name] = evaluated()
        k.value = 0.0
    _update()
    if face_keys:
        new.shape_key_add(name="Basis", from_mix=False)
        for k in face_keys:
            sk = new.shape_key_add(name=k.name, from_mix=False)
            set_key_co(sk, deltas[k.name])
            sk.value = 0.0
    for m in obj.modifiers:
        m.show_viewport = saved_mods[m.name]
    if "_subsurf_levels" in saved_mods:
        m, lv = saved_mods["_subsurf_levels"]
        m.levels = lv
    if keys:
        for k in keys:
            k.value = values[k.name]
    return new


def export_materials(src, dst, spec):
    mat = spec.get(src.name)
    if mat is not None:
        set_single_material(dst, mat)
    elif src.data.materials:
        set_single_material(dst, src.data.materials[0])


def cut_skin_under(body, garments, reach=0.03, inside=0.015):
    """Delete baked body faces that lie under a baked garment: a vertex is covered when a ray along its normal hits
    a garment within `reach`. In the export the body is an unsubdivided cage, so skin that Blender's subdivided render
    keeps just under a tight shirt pokes through it in the glb (shoulders, collar, waist)."""
    gbm = bmesh.new()
    for g in garments:
        tmp = bmesh.new()
        tmp.from_mesh(g.data)
        tmp.transform(g.matrix_world)
        me = bpy.data.meshes.new("_tmp")
        tmp.to_mesh(me)
        tmp.free()
        gbm.from_mesh(me)
        bpy.data.meshes.remove(me)
    tree = BVHTree.FromBMesh(gbm)
    gbm.free()
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.normal_update()
    mw = body.matrix_world
    covered = set()
    for v in bm.verts:
        p = mw @ v.co
        n = (mw.to_3x3() @ v.normal).normalized()
        hit = tree.ray_cast(p + n * 0.0005, n, reach)
        # also skin lying just outside a garment surface (the cloth sank into the unsubdivided body)
        back = tree.ray_cast(p, -n, inside)
        if hit[0] is not None or back[0] is not None:
            covered.add(v.index)
    kill = [f for f in bm.faces if all(v.index in covered for v in f.verts)]  # any() opened notches at the hems
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.to_mesh(body.data)
    bm.free()
    log("export: removed %d body faces under clothes" % len(kill))


def export_glb(built, out_path):
    scene = bpy.context.scene
    col = bpy.data.collections.new("EXPORT")
    scene.collection.children.link(col)
    dg = lambda: bpy.context.evaluated_depsgraph_get()
    spec = {}
    # exporter cannot read the node-group SSS skin: use a Principled copy with the same (tinted) diffuse
    skin_exp = principled_material("skin", colour=(0.8, 0.6, 0.5), image=built["skin_img"], roughness=0.55, specular=0.35)
    spec[built["basemesh"].name] = skin_exp
    targets = [built["basemesh"]] + [v[0] for v in built["assets"].values()] + list(built["outfit"])
    export_objs = []
    for obj in targets:
        new = bake_posed_copy(obj, dg)
        export_materials(obj, new, spec)
        if obj == built["basemesh"]:
            # restore vertex group-based helper cut on the baked copy
            body_helper_cut(new)
        col.objects.link(new)
        for poly in new.data.polygons:
            poly.use_smooth = True
        export_objs.append(new)
    garment_exports = [e for o, e in zip(targets, export_objs) if o in built["outfit"] and len(e.data.vertices) >= 50
                       and not any(k in o.name.lower() for k in ("buckle", "emblem", "shoe"))]
    if garment_exports:
        cut_skin_under(export_objs[0], garment_exports)
    strands = bpy.data.objects.get("Human.strands")
    if strands is not None and strands.type == "CURVES":
        # glTF has no curves: hair goes out as ribbons
        import hair_strands
        rig = built["rig"]
        hb = rig.pose.bones["head"]
        rib = hair_strands.ribbons(strands, rig.matrix_world @ ((hb.head + hb.tail) / 2))
        col.objects.link(rib)
        export_objs.append(rib)
    log("export objects:", [(o.name, len(o.data.vertices), len(o.data.shape_keys.key_blocks) - 1 if o.data.shape_keys else 0) for o in export_objs])
    bpy.ops.object.select_all(action="DESELECT")
    for o in export_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = export_objs[0]
    bpy.ops.export_scene.gltf(
        filepath=out_path, export_format="GLB", use_selection=True, export_apply=False, export_morph=True,
        export_morph_normal=False, export_skins=False, export_materials="EXPORT", export_yup=True,
        export_cameras=False, export_lights=False, export_animations=False, export_image_format="AUTO")
    log("wrote", out_path, os.path.getsize(out_path) // 1024, "KiB")
    for o in export_objs:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(col)


def export_props(props, out_path):
    """Furniture as static meshes with modifiers applied (comm_video.py places them with the character)."""
    bpy.ops.object.select_all(action="DESELECT")
    for o in props:
        o.select_set(True)
    bpy.context.view_layer.objects.active = props[0]
    bpy.ops.export_scene.gltf(
        filepath=out_path, export_format="GLB", use_selection=True, export_apply=True, export_yup=True,
        export_materials="EXPORT", export_cameras=False, export_lights=False, export_animations=False)
    log("wrote", out_path, os.path.getsize(out_path) // 1024, "KiB")


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------

def setup_render(width, height, samples):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except TypeError:
        pass
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transparent_max_bounces = 6
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    scene.cycles.sample_clamp_indirect = 6.0
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    world = bpy.data.worlds.new("studio")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.18, 0.18, 0.2, 1)
    bg.inputs[1].default_value = 1.0
    scene.world = world


def make_light(name, energy, loc, scale, parent, colour=(1, 1, 1), size=3.0):
    data = bpy.data.lights.new(name, "AREA")
    data.energy = energy * scale * scale
    data.color = colour
    data.size = size * scale
    obj = bpy.data.objects.new(name, data)
    obj.location = Vector(loc) * scale
    obj.rotation_euler = (-Vector(obj.location)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = parent
    return obj


def subject_bounds(objs):
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in objs:
        ev = o.evaluated_get(dg)
        mw = o.matrix_world
        co = np.array([(mw @ v.co)[:] for v in ev.data.vertices])
        pts.append(co)
    pts = np.concatenate(pts)
    return pts.min(axis=0), pts.max(axis=0), pts


def frame_camera(cam, target, direction, pts, margin=0.9, lens=60.0, iters=6):
    """Place cam looking at target from `direction` (unit vector from target towards camera), at the distance
    that fits pts inside `margin` of the frame."""
    from bpy_extras.object_utils import world_to_camera_view

    scene = bpy.context.scene
    cam.data.lens = lens
    dist = 4.0
    for _ in range(iters):
        cam.location = Vector(target) + Vector(direction) * dist
        cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        ext = 0.0
        for p in pts:
            c = world_to_camera_view(scene, cam, Vector(p))
            ext = max(ext, abs(c.x - 0.5) * 2, abs(c.y - 0.5) * 2)
        dist = dist * max(ext, 0.05) / margin
    cam.location = Vector(target) + Vector(direction) * dist
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()


def set_keys(built, names, value):
    objs = [built["basemesh"], built["assets"]["eyebrows"][0], built["assets"]["eyelashes"][0],
            built["assets"]["teeth"][0], built["assets"]["tongue"][0]]
    for o in objs:
        for n in names:
            if o.data.shape_keys and n in o.data.shape_keys.key_blocks:
                o.data.shape_keys.key_blocks[n].value = value


def render_previews(desc, built, out_dir, samples=24, only=None):
    scene = bpy.context.scene
    prev = os.path.join(out_dir, "previews")
    os.makedirs(prev, exist_ok=True)
    rig = built["rig"]
    all_objs = [built["basemesh"]] + [v[0] for v in built["assets"].values()] + list(built["outfit"])
    lo, hi, pts = subject_bounds(all_objs)
    centre = (lo + hi) / 2
    # frame the whole subject, or just the upper body when the description asks for a waist-up / bust shot
    f = desc.framing.lower()
    pts_fit = pts
    if has(f, "waist", "half", "upper body", "three-quarter") and not has(f, "full"):
        keep = pts[:, 2] > lo[2] + 0.5 * (hi[2] - lo[2])
        pts_fit = pts[keep]
    elif has(f, "bust", "head and shoulders", "portrait"):
        keep = pts[:, 2] > lo[2] + 0.72 * (hi[2] - lo[2])
        pts_fit = pts[keep]
    fit_c = (pts_fit.min(axis=0) + pts_fit.max(axis=0)) / 2
    size = float(max(hi - lo))
    scale = size / 2.0

    setup_render(768, 960, samples)
    cam_data = bpy.data.cameras.new("cam")
    cam = bpy.data.objects.new("cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    lrig = bpy.data.objects.new("lightrig", None)
    scene.collection.objects.link(lrig)
    lrig.location = Vector(fit_c)
    make_light("key", 550, (-3.5, -4.5, 3.5), scale, lrig)
    make_light("fill", 160, (4.5, -3.5, 0.5), scale, lrig, (0.85, 0.9, 1.0))
    make_light("rim", 700, (2.5, 4.5, 3.0), scale, lrig)

    wide = (pts_fit[:, :2].max(axis=0) - pts_fit[:, :2].min(axis=0)).max() > 1.15 * (pts_fit[:, 2].max() - pts_fit[:, 2].min())
    res = (960, 768) if wide else (768, 960)

    def shot(name, az_deg, target, pts_for, lens, margin, elev_deg=6.0, res_override=None, rig_rot=True):
        scene.render.resolution_x, scene.render.resolution_y = res_override or res
        a, e = math.radians(az_deg), math.radians(elev_deg)
        direction = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
        frame_camera(cam, target, direction, pts_for, margin=margin, lens=lens)
        lrig.rotation_euler = (0, 0, a)
        scene.render.filepath = os.path.join(prev, name)
        t = time.time()
        bpy.ops.render.render(write_still=True)
        log("rendered", name, "in %.0fs" % (time.time() - t))

    if only is None or "tex" in only:
        for az in (0, 35, 325, 90):
            shot("tex_%03d.png" % az, az, fit_c, pts_fit, 60.0, 0.92)
    # head close-ups follow the head bone
    head_w = rig.matrix_world @ rig.pose.bones["head"].head
    head_t = rig.matrix_world @ rig.pose.bones["head"].tail
    # centre on the face (lower part of the head bone, eye level) so a tilted or reclining head stays framed
    hc = head_w + 0.12 * (head_t - head_w)
    hpts = pts[(np.linalg.norm(pts - np.array(hc), axis=1) < 0.14)]
    if len(hpts) == 0:
        hpts = np.array([hc])
    if only is None or "head" in only:
        shot("headshot.png", 0, hc, hpts, 85.0, 0.9, elev_deg=2.0, res_override=(768, 768))
    if only is None or "face" in only:
        set_keys(built, ["blink"], 1.0)
        shot("blink.png", 0, hc, hpts, 85.0, 0.9, elev_deg=2.0, res_override=(768, 768))
        set_keys(built, ["blink"], 0.0)
        set_keys(built, ["mouth_open"], 1.0)
        shot("mouth_open.png", 0, hc, hpts, 85.0, 0.9, elev_deg=2.0, res_override=(768, 768))
        set_keys(built, ["mouth_open"], 0.0)
    if only is None or "clay" in only:
        clay_materials(all_objs)
        shot("clay_035.png", 35, fit_c, pts_fit, 60.0, 0.92)


def clay_materials(objs):
    """Replace every material by plain grey; alpha-cut materials (hair, brows, lashes) keep their alpha."""
    grey = srgb_to_linear((0.62, 0.62, 0.62))
    clay = principled_material("clay", colour=(0.62, 0.62, 0.62), roughness=0.75, specular=0.3)
    for o in objs:
        for i, m in enumerate(o.data.materials):
            bsdf = next((n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None) if m and m.use_nodes else None
            if bsdf is not None and bsdf.inputs["Alpha"].is_linked:
                for l in list(bsdf.inputs["Base Color"].links):
                    m.node_tree.links.remove(l)
                bsdf.inputs["Base Color"].default_value = (*grey, 1.0)
            else:
                o.data.materials[i] = clay


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------

def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    pos = [a for a in argv if not a.startswith("--")]
    if len(pos) < 2:
        print(__doc__)
        sys.exit(2)
    json_path, out_dir = os.path.abspath(pos[0]), os.path.abspath(pos[1])
    flags = {a for a in argv if a.startswith("--")}
    samples = 24
    for a in flags:
        if a.startswith("--samples="):
            samples = int(a.split("=")[1])
    with open(json_path, encoding="utf8") as f:
        desc = Description(json.load(f))
    desc.base_dir = os.path.dirname(os.path.abspath(json_path))
    if desc.body_fit and not os.path.isabs(desc.body_fit):
        desc.body_fit = os.path.join(os.path.dirname(os.path.abspath(json_path)), desc.body_fit)
    if desc.face_texture and not os.path.isabs(desc.face_texture):
        desc.face_texture = os.path.join(os.path.dirname(os.path.abspath(json_path)), desc.face_texture)
    os.makedirs(out_dir, exist_ok=True)
    log("building", json_path, "->", out_dir)
    built = build(desc, out_dir)

    bpy.ops.file.pack_all()
    blend_path = os.path.join(out_dir, "human.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path, compress=True)
    log("saved", blend_path)
    if "--no-export" not in flags:
        export_glb(built, os.path.join(out_dir, "model.glb"))
        props_path = os.path.join(out_dir, "props.glb")
        if built["props"]:
            export_props(built["props"], props_path)
        elif os.path.exists(props_path):
            os.remove(props_path)
    if "--no-render" not in flags:
        only = None
        for a in flags:
            if a.startswith("--only="):
                only = set(a.split("=")[1].split(","))
        render_previews(desc, built, out_dir, samples=samples, only=only)
    log("done")


if not os.environ.get("BUILD_HUMAN_NO_MAIN"):
    main()
