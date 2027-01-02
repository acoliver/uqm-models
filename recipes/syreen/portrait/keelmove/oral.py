"""Native-expression oral geometry using the supplied Commander dental model."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT.parents[2] / "recipes"
sys.path.insert(0, str(RECIPES))
from commander.station.dental import Dental, MOUTH_CENTER


@lru_cache(maxsize=1)
def _body():
    from opal.skin import skin_render

    return skin_render.model()


@lru_cache(maxsize=1)
def _motion():
    with np.load(ROOT / "keelmove/motion.npz", allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


@lru_cache(maxsize=1)
def _study(key: str):
    if key not in ("003", "040"):
        raise ValueError("key must be '003' or '040'")
    with np.load(ROOT / f"keelmove/expression-study/delivery/{key}.npz", allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


@lru_cache(maxsize=1)
def _dental():
    return Dental(RECIPES / "commander/station/assets/oral.npz")


def body_faces() -> np.ndarray:
    """Return the unchanged native body topology."""
    return _body()["f"].copy()


def _head_local(key: str, frame: int) -> tuple[np.ndarray, int, float]:
    study = _study(str(key))
    if not isinstance(frame, (int, np.integer)) or frame < 0 or frame >= len(study["v"]):
        raise IndexError(f"frame {frame} outside {key} expression study")
    body = _body()
    motion = _motion()
    index = int(study["indices"][frame])
    head = list(body["names"]).index("c_head")
    bind = body["studio_rest_head_state"]
    q = Rotation.from_quat(bind[3:7]) * Rotation.from_quat(motion["state"][index, head, 3:7]).inv()
    local = q.apply(study["v"][frame] - motion["joints"][index, head]) + bind[:3] * 10.0
    return local, index, float(study["weights"][frame, 0])


@lru_cache(maxsize=1)
def _bridge_faces() -> np.ndarray:
    body = _body()
    motion = _motion()
    study = _study("040")
    head = list(body["names"]).index("c_head")
    bind = body["studio_rest_head_state"]

    def local(frame):
        index = int(study["indices"][frame])
        q = Rotation.from_quat(bind[3:7]) * Rotation.from_quat(motion["state"][index, head, 3:7]).inv()
        return q.apply(study["v"][frame] - motion["joints"][index, head]) + bind[:3] * 10.0

    neutral, open_pose = local(0), local(3)
    faces = body["f"]
    displacement = (neutral - open_pose)[:, 1]
    mask = (np.ptp(displacement[faces], axis=1) > 4.0) & (neutral[faces].mean(axis=1)[:, 2] > 100.0)
    selected = np.flatnonzero(mask)
    if len(selected) != 30:
        raise ValueError(f"native inner-mouth bridge changed: expected 30 triangles, found {len(selected)}")
    return selected


def _speech_lip_delta(local: np.ndarray, jaw: float, smirk: float = 0.0) -> np.ndarray:
    """Lift and soften the native lip contour with a skull-local jaw field."""
    local = np.asarray(local)
    if local.ndim != 2 or local.shape[1] != 3 or not np.isfinite(local).all():
        raise ValueError("local vertices must be a finite (n, 3) array")
    if not np.isfinite(jaw) or not np.isfinite(smirk) or not 0.0 <= smirk <= 1.0:
        raise ValueError("jaw and smirk must be finite and smirk must be in [0, 1]")
    delta = np.zeros_like(local)
    if jaw <= 0.04 or smirk == 1.0:
        return delta

    # The native upper/lower centre pair anchors a 3D field; its tails fade
    # through the folds so neither lip boundary terminates at a sharp corner.
    seam = local[[3318, 3319]].astype(np.float64).mean(axis=0)
    points = local.astype(np.float64, copy=False)
    scaled = (points - seam) / np.asarray((24.0, 13.0, 14.0))
    radius = np.linalg.norm(scaled, axis=1)
    support = np.clip((1.0 - radius) / 0.42, 0.0, 1.0)
    support = support * support * (3.0 - 2.0 * support)
    from scipy.spatial import cKDTree

    bridge = _body()["f"][_bridge_faces()].ravel()
    fold_distance = cKDTree(points[np.unique(bridge)]).query(points, k=1)[0]
    fold_support = np.clip((12.0 - fold_distance) / 5.0, 0.0, 1.0)
    fold_support = fold_support * fold_support * (3.0 - 2.0 * fold_support)
    core = np.exp(-0.5 * np.square(radius)) * support * fold_support
    # Upper tissue receives the full lift; the opposing rim follows gently,
    # preserving the aperture while rounding the two sides of the contour.
    upper = np.clip((points[:, 1] - seam[1] + 4.0) / 8.0, 0.0, 1.0)
    contour = 0.78 + 0.22 * upper
    activation = np.clip((float(jaw) - 0.04) / 0.18, 0.0, 1.0)
    activation = activation * activation * (3.0 - 2.0 * activation)
    delta[:, 1] = (1.8 * activation * (1.0 - float(smirk)) * core * contour).astype(delta.dtype)
    return delta


def landmark_gap(key, frame):
    """Measure keyed upper/lower lip separation in the registered head space."""
    local, _, _ = _head_local(str(key), int(frame))
    # The lip folds overlap at rest. A distance would report a false opening.
    return max(0., float(local[3318, 1] - local[3319, 1]))


def _safe_lip_pose(native: np.ndarray, corrected: np.ndarray, jaw: float,
                   smirk: float) -> np.ndarray:
    """Apply the aperture field without reversing any native face orientation."""
    delta = _speech_lip_delta(native, jaw, smirk)
    if not np.any(delta):
        return corrected
    faces = _body()["f"]
    source = np.asarray(native, dtype=np.float64)[faces]
    source_normal = np.cross(source[:, 1] - source[:, 0], source[:, 2] - source[:, 0])
    source_area = np.einsum("ij,ij->i", source_normal, source_normal)
    baseline = np.asarray(corrected, dtype=np.float64)
    displacement = delta.astype(np.float64, copy=False)

    def safe(amount):
        posed = (baseline + amount * displacement)[faces]
        normal = np.cross(posed[:, 1] - posed[:, 0], posed[:, 2] - posed[:, 0])
        return np.all(np.einsum("ij,ij->i", source_normal, normal) >= 0.1505 * source_area)

    if safe(1.0):
        return corrected + delta
    low, high = 0.0, 1.0
    for _ in range(24):
        middle = (low + high) * 0.5
        if safe(middle):
            low = middle
        else:
            high = middle
    return corrected + (delta * low).astype(corrected.dtype, copy=False)



def head_transform(index):
    h = list(_body()['names']).index('c_head')
    st = _motion()['state'][:, h]
    origin = _motion()['joints'][index, h]
    absolute = Rotation.from_quat(st[index, 3:7])
    relative = absolute * Rotation.from_quat(st[0, 3:7]).inv()
    return absolute, relative, origin


@lru_cache(maxsize=1)
def _neutral_dental_seam_shift() -> float:
    from opal.skin import skin_render
    from keelmove import neutral

    reference = _head_local("040", 0)[0]
    uv, _ = skin_render.still.face_map()
    return float(neutral.correction(reference, uv)[[3318, 3319], 1].mean())


def dental_registration(smirk: float = 0.0) -> tuple[Rotation, np.ndarray]:
    """Register the rigid oral assembly to neutral lips, restoring source pose at full smirk."""
    if not np.isfinite(smirk) or not 0.0 <= smirk <= 1.0:
        raise ValueError("smirk must be finite and in [0, 1]")
    seam_drop = _neutral_dental_seam_shift()
    rotation = Rotation.from_euler("z", 2.2 * float(smirk), degrees=True)
    translation = np.array((3.0, 1552.8 + seam_drop * (1.0 - float(smirk)), 131.0))
    return rotation, translation


def _cavity(local, faces, selected):
    # The entire strip is boundary. Extrude its perimeter towards the pharynx,
    # retaining the original indices at the inner lip. Close the back with a fan.
    strip = faces[selected]
    edges = np.vstack([strip[:, [i, (i+1)%3]] for i in range(3)])
    _, first, degree = np.unique(np.sort(edges, axis=1),axis=0,return_index=True,return_counts=True)
    rim = edges[first[degree == 1]]
    ids = np.unique(rim)
    a,b = rim.T
    offsets = [local[ids]]
    rings = [ids]
    # Use the folded lip's facing side rather than its inverted neutral height.
    lower = np.isin(ids, [4782,3692,3581,3482,3481,3483,3319,2743,433,597,595,596,695,806,1896])
    side = np.where(lower, -1., 1.)
    side[np.isin(ids,[3691,805])] = 0
    walls = []
    for k in range(1, 9):
        u = k / 8
        end = offsets[0].copy()
        end[:, 0] += (end[:,0]-3)*.44*u
        end[:, 1] += side * 13*u
        end[:, 2] -= 45*u
        offsets.append(end)
        rings.append(len(local) + (k-1)*len(ids) + np.arange(len(ids)))
        c,d = rings[-1][np.searchsorted(ids, rim)].T
        walls.extend((np.c_[a,b,d],np.c_[a,d,c]))
        a,b = c,d
    walls.append(np.c_[a,b,np.full(len(a),len(local)+8*len(ids))])
    return np.vstack([*offsets[1:], offsets[-1].mean(0)]), np.vstack(walls)


def corrected_body(key: str, frame: int, smirk: float = 0.0) -> np.ndarray:
    """Return the keyed body with neutral lips and an optional voluntary smirk."""
    from opal.skin import skin_render
    from keelmove import neutral

    local, index, _ = _head_local(key, frame)
    reference, _, _ = _head_local(key, 0)
    uv, _ = skin_render.still.face_map()
    corrected = neutral.correct(local, uv, reference, smirk=smirk)
    corrected = _safe_lip_pose(local, corrected, _head_local(key, frame)[2], smirk)
    absolute, _, _ = head_transform(index)
    bind = _body()['studio_rest_head_state']
    transform = absolute * Rotation.from_quat(bind[3:7]).inv()
    return (_study(key)['v'][frame] + transform.apply(corrected - local)).astype('f')


def geometry(key, frame, smirk: float = 0.0):
    study = _study(key)
    local,index,jaw = _head_local(key,frame)
    from opal.skin import skin_render
    from keelmove import neutral

    uv, _ = skin_render.still.face_map()
    reference = _head_local(key, 0)[0]
    raw_local = local
    local = neutral.correct(local, uv, reference, smirk=smirk)
    local = _safe_lip_pose(raw_local, local, jaw, smirk)
    absolute,_,origin = head_transform(index)
    bind = _body()['studio_rest_head_state']
    transform = absolute * Rotation.from_quat(bind[3:7]).inv()
    body = study['v'][frame] + transform.apply(local - raw_local)
    selected = _bridge_faces()
    cavity, walls = _cavity(local, _body()['f'], selected)
    teeth = _dental()
    opening = min(1.,jaw*8./(.262*11.4))
    tip = float(study['weights'][frame,3])
    advance = float(study['weights'][frame,1])
    arch, dental_f, color = teeth.pose(opening,tip,advance)
    dental_rotation, dental_translation = dental_registration(smirk)
    arch = dental_rotation.apply(arch-MOUTH_CENTER) + dental_translation
    used, remap = np.unique(dental_f.ravel(),return_inverse=True)
    extra = transform.apply(np.vstack([cavity,arch[used]]) - bind[:3]*10) + origin
    base = np.delete(_body()['f'],selected,axis=0)
    f = np.vstack([base,walls,remap.reshape(-1,3)+len(body)+len(cavity)]).astype('i')
    rgb = np.zeros((len(f),3),np.uint8)
    rgb[len(base):] = [38,10,18]
    rgb[-len(color):] = color
    part = np.r_[np.zeros(len(base),'B'),np.ones(len(walls),'B'),teeth._face_parts].astype('B')
    return dict(v=np.vstack([body,extra]).astype('f'),f=f,part=part,rgb=rgb,aperture=jaw)


def teeth_visible(mesh, yaw=0.):
    from opal.skin import skin_render as skin
    c = skin.still.camera(_body(),'portrait',yaw)[1]
    p = mesh['v'] @ c[:3] + c[3]
    p[:,:2] += [210,130] - p[2747,:2]
    _,tri,_ = skin.raster(p,mesh['f'],420,260)
    return bool(np.isin(mesh['part'][tri[tri>=0]],(3,5)).any())


def texture(source: np.ndarray | None = None) -> np.ndarray:
    """Return the portrait atlas with a relaxed, skull-registered lip seam."""
    from estuary.material import closed_atlas
    if source is None:
        from opal.skin.skin_render import portrait_texture
        source = portrait_texture()
    result = closed_atlas(source)
    crop = result[681:839, 635:954, :3]
    rows, columns = np.mgrid[0:crop.shape[0], 0:crop.shape[1]].astype(np.float32)
    contact = result[681:839, 635:911, :3]
    trace = np.argmin(contact.mean(axis=2), axis=0).astype(np.float32)
    trace = np.pad(trace, (0, crop.shape[1] - len(trace)), mode="edge")
    atlas_u = columns + 635.
    rise = np.clip((atlas_u - 850.) / 50., 0., 1.)
    rise = rise * rise * (3. - 2. * rise)
    fall = np.clip((953. - atlas_u) / 53., 0., 1.)
    fall = fall * fall * (3. - 2. * fall)
    vertical = np.clip(1. - np.abs(rows - trace[None, :]) / 60., 0., 1.)
    vertical = vertical * vertical * (3. - 2. * vertical)
    y_shift = 12. * rise * fall * vertical
    import cv2
    map_y = rows - y_shift
    remapped = cv2.remap(crop, columns, map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    low = np.min(result[..., :3], axis=(0, 1))
    high = np.max(result[..., :3], axis=(0, 1))
    result[681:839, 635:954, :3] = np.clip(remapped, low, high)
    return result


@lru_cache(maxsize=1)
def _seam_gain():
    # A unit atlas isolates the artificial closed seam without sampling any painted teeth.
    mask = texture(np.ones((1204, 1306, 4), dtype=np.float32))[681:839, 635:911, :1]
    return 1. / mask - 1.


def opening_texture(closed: np.ndarray, gap: float) -> np.ndarray:
    """Release the contact shadow on the dental-free atlas as the folds separate."""
    if not np.isfinite(gap) or gap < 0.:
        raise ValueError("mouth gap must be finite and non-negative")
    if gap == 0.:
        return closed
    fraction = min(gap / 4., 1.)
    result = closed.copy()
    result[681:839, 635:911, :3] *= 1. + _seam_gain() * fraction**2 * (3. - 2.*fraction)
    return result
