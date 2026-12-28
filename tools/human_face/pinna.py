"""Landmark-driven bilateral pinna relief in the Commander world frame."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EarLandmarks:
    """World-space ear anchor and controls for placement, shape and orientation."""

    center_y: float = 1606.0
    center_z: float = 18.0
    inner_x: float = 61.0
    outer_x: float = 91.0
    y_radius: float = 20.0
    z_radius: float = 19.0
    height_scale: float = 1.0
    tilt_degrees: float = 7.0
    helix_roll: float = 0.16
    outer_helix_inset: tuple = (2.5, 3.0)
    plate_retraction: float = 2.0
    posterior_retraction: float = 3.0
    superior_helix_recline: float = 4.0
    lobe_attachment_offset: float = -12.0
    lobe_tip_offset: float = -26.0
    lobe_attachment_rise: float = 3.9
    lobe_tip_drop: float = 4.2
    helix_top_rounding: float = 0.18
    crus_extent: float = 0.62
    lobule_recess: float = 1.85

    @property
    def lobe_attachment_y(self):
        return self.center_y + self.lobe_attachment_offset

    @property
    def lobe_tip_y(self):
        return self.center_y + self.lobe_tip_offset


DEFAULT = EarLandmarks()


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gauss(value, radius):
    return np.exp(-np.square(value / radius))


def _chart(y, z, landmarks):
    angle = np.deg2rad(landmarks.tilt_degrees)
    dy = y - landmarks.center_y
    dz = z - landmarks.center_z
    # Positive tilt leans the superior helix toward the rear of the head.
    u = (dy - np.tan(angle) * dz) / landmarks.y_radius
    w = (dz + np.tan(angle) * dy) / landmarks.z_radius
    return u, w


def _cartilage_height(u, w, landmarks):
    """One signed cartilage profile shared by vertex relief and fold shading."""
    # u increases upwards, w towards the face. Only the upper and posterior
    # arcs carry a rolled margin. Cartilage ends before the soft lobule.
    upper = _smooth((u - .15) / .65)
    radius = 1.06 + landmarks.helix_top_rounding * upper * .4
    radial = np.hypot(u / radius, (w + .08 * upper) / (1.02 + .07 * u))
    plate = .62 * _gauss(u, .92) * _gauss(w, .92)
    roll = _smooth((u + .78 - .86 * _smooth((w + .65) / .78)) / .36)
    helix = 1.72 * _gauss(radial - .88, .125 + .05 * upper) * roll
    helix *= 1. + landmarks.helix_roll * upper
    root = _gauss(u - .12 - .22 * w, .102) * _gauss(w - .53, .36)
    helix += 1.08 * root * _smooth((w - .86 + landmarks.crus_extent) / .20)

    concha = -1.18 * _gauss(u + .10, .38) * _gauss(w - .12, .34)
    stem_curve = -.35 + .68 * (u - .03)**2
    stem = 1.5 * _gauss(w - stem_curve, .14) * _gauss(u + .12, .55)
    split = _smooth((u - .03) / .24) * _smooth((.81 - u) / .31)
    crus_a = 1.12 * _gauss(w + .32 - .91 * (u - .15), .12) * split
    crus_b = .86 * _gauss(w + .32 + .29 * (u - .15), .12) * split
    fossa = -.68 * _gauss(u - .46, .23) * _gauss(w + .19, .18)
    scapha = -.43 * _gauss(u - .21, .55) * _gauss(w + .64, .15)

    tragus = 1.10 * _gauss(u + 0.38, 0.18) * _gauss(w - 0.78, 0.18)
    antitragus = 0.73 * _gauss(u + 0.63, 0.20) * _gauss(w + 0.36, 0.19)
    notch = -1.30 * _gauss(u + 0.49, 0.19) * _gauss(w - 0.48, 0.19)

    # A lobe is a broad rounded lower bulb. Its upper attachment is narrow and
    # tucked inward; its lower/lateral tip remains free of the cheek-side root.
    lobe_shape = _gauss((u + 1.22) / 0.53, 1.0) * _gauss(w + 0.04, 0.49)
    lobe = 1.34 * lobe_shape
    inset_root = -0.54 * _gauss(u + 0.70, 0.19) * _gauss(w + 0.02, 0.28)
    return plate + helix + concha + stem + crus_a + crus_b + fossa + scapha + tragus + antitragus + notch + lobe + inset_root


def rim_height(z, landmarks=DEFAULT):
    """Return superior rim world-y coordinates at lateral ``z`` samples.

    The smooth arch is centered on the ear anchor, follows its tilt, and shares
    the same height scaling and z extent as :func:`field`.
    """
    z = np.asarray(z, dtype=np.float64)
    if not np.isfinite(z).all():
        raise ValueError("z must contain only finite values")
    dz = (z - landmarks.center_z) / landmarks.z_radius
    arch = 30.0 * np.sqrt(np.clip(1.0 - dz * dz, 0.0, 1.0))
    lean = np.tan(np.deg2rad(landmarks.tilt_degrees)) * (z - landmarks.center_z)
    return landmarks.center_y + landmarks.height_scale * (arch + lean)


def _region_gate(side, y, z, landmarks):
    return (_smooth((side - landmarks.inner_x) / 6.0)
            * _smooth((landmarks.outer_x - side) / 6.0)
            * _smooth((y - (landmarks.center_y - 31.0)) / 7.0)
            * _smooth((landmarks.center_y + 31.0 - y) / 7.0)
            * _smooth((z - (landmarks.center_z - 22.0)) / 7.0)
            * _smooth((landmarks.center_z + 22.0 - z) / 7.0))


def _superior_recline(side, y, z, landmarks):
    """Smooth posterior retreat of the superior helix, in world millimetres."""
    dy = y - landmarks.center_y
    support = _smooth(dy / 13.) * _smooth((42. - dy) / 10.)
    support *= _smooth((z - landmarks.center_z + 26.) / 14.)
    support *= _smooth((landmarks.center_z + 21. - z) / 16.)
    support *= _smooth((side - landmarks.inner_x - 8.0) / 8.0)
    support *= _smooth((landmarks.outer_x + 1.0 - side) / 7.0)
    return np.clip(landmarks.superior_helix_recline, 0.0, 5.0) * support


def field(v, landmarks=DEFAULT):
    """Return ``(mask, delta)`` for a bilateral cartilage relief over vertices."""
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("v must have shape (N, 3)")
    if not np.isfinite(v).all():
        raise ValueError("v must contain only finite coordinates")
    x, y, z = v.T
    side = np.abs(x)
    recline = _superior_recline(side, y, z, landmarks)
    u, w = _chart(y, z, landmarks)
    gate = _region_gate(side, y, z, landmarks)
    profile = _cartilage_height(u, w, landmarks) * landmarks.height_scale
    # Taper the vertical/lateral plate edges and leave the far side unmodified.
    profile *= gate
    rim_recline = 2.5 * gate * _gauss(np.sqrt(u * u + w * w) - 0.88, 0.28)
    # The open anterior root merges into the head without the full rolled inset.
    rim_recline *= 1. - .56 * _smooth((w - .42) / .33) * _smooth((.41 - u) / .41)
    plate_retract_gate = gate * _smooth((side - landmarks.inner_x - 5.0) / 6.0)
    plate_retract_gate *= _smooth((u + 0.82) / 0.35) * _smooth((1.10 - u) / 0.35)
    plate_retract_gate *= _smooth((w + 0.72) / 0.28) * _smooth((0.68 - w) / 0.22)
    posterior_rim = _smooth((side - landmarks.inner_x - 17.0) / 5.0)
    posterior_rim *= _smooth((landmarks.outer_x - side) / 4.0)
    posterior_rim *= _smooth((31.0 - np.abs(y - landmarks.center_y)) / 5.0)
    posterior_rim *= _smooth((22.0 - np.abs(z - landmarks.center_z)) / 5.0)
    posterior_rim *= _smooth((u + 0.90) / 0.24) * _smooth((1.78 - u) / 0.32)
    posterior_rim *= _smooth((w + 1.10) / 0.28) * _smooth((0.82 - w) / 0.32)
    displacement = np.zeros_like(v)
    # The plate and posterior arc describe one cartilage surface. Crossfade
    # the two targets rather than summing their pull at shared vertices.
    retract = landmarks.plate_retraction * plate_retract_gate * (1.0 - posterior_rim)
    retract += landmarks.posterior_retraction * posterior_rim
    displacement[:, 0] = np.sign(x) * (profile - rim_recline - retract)
    rim_set = _smooth((side - 79.0) / 3.0) * _smooth((landmarks.outer_x + 2.0 - side) / 4.0)
    rim_set *= _smooth((np.sqrt(u * u + w * w) - 0.55) / 0.16) * _smooth((w - 0.55) / 0.20)
    rim_set *= gate
    side_inset = np.where(x >= 0.0, landmarks.outer_helix_inset[0], landmarks.outer_helix_inset[1])
    displacement[:, 0] -= np.sign(x) * side_inset * rim_set
    displacement[:, 1] = -0.24 * u * np.maximum(profile, 0.0) * gate
    displacement[:, 2] = 0.20 * w * np.maximum(profile, 0.0) * gate - recline
    # Rise gently at the attachment and retain a soft, unsupported lobule.
    # The base and free edge start at almost the same height. Distinguish
    # them by distance from the head, rather than by their input elevation.
    lower = _gauss(y - landmarks.lobe_tip_y + 2., 8.) * _gauss(z - landmarks.center_z - 11., 11.)
    lower *= _smooth((side - landmarks.inner_x) / 6.) * _smooth((landmarks.outer_x - side) / 8.)
    lower *= _smooth((y - landmarks.center_y + 37.) / 6.) * _smooth((landmarks.center_z + 27. - z) / 6.)
    lateral_tip = _smooth((side - landmarks.inner_x - 8.) / 6.8)
    rise = landmarks.lobe_attachment_rise * _smooth((landmarks.lobe_attachment_y - y) / 10.)
    displacement[:, 1] += (rise * (1. - lateral_tip) - landmarks.lobe_tip_drop * lateral_tip) * lower
    displacement[:, 0] += np.sign(x) * (2.5 * lateral_tip - 3.25) * lower
    # The anterior bridge meets the cheek above and medial to the free edge.
    # Blend across the junction while leaving the back of the lobe in place.
    bridge = _gauss(y - landmarks.lobe_tip_y + 3., 6.)
    bridge *= _smooth((16. - np.abs(y - landmarks.lobe_tip_y + 3.)) / 6.)
    bridge *= _smooth((side - landmarks.inner_x - 2.) / 6.) * _smooth((landmarks.inner_x + 15. - side) / 5.)
    bridge *= _smooth((z - landmarks.center_z - 10.) / 6.) * _smooth((landmarks.center_z + 25. - z) / 7.)
    recess = np.clip(landmarks.lobule_recess, 0., 2.5) * bridge
    displacement[:, 0] -= np.sign(x) * .65 * recess
    displacement[:, 1] += recess
    mask = ((side > landmarks.inner_x) & (side < landmarks.outer_x)
            & (y > landmarks.center_y - 31.0) & (y < landmarks.center_y + 31.0)
            & (z > landmarks.center_z - 22.0) & (z < landmarks.center_z + 22.0)
            & (gate > 1e-5))
    mask |= (lower > .001) | (recline > .001) | (recess > .001)
    displacement[~mask] = 0.0
    return mask, displacement


def shade(p, n, rgb, *, yaw=0., landmarks=DEFAULT):
    """Apply cartilage fold lighting to visible anterior ear vertices only."""
    p = np.asarray(p, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    out = np.asarray(rgb, dtype=float).copy()
    if p.ndim != 2 or p.shape[1] != 3 or n.shape != p.shape or out.shape != p.shape:
        raise ValueError("p, n and rgb must have matching shape (N, 3)")
    if not len(p):
        return out
    x, y, z = p.T
    side = np.abs(x)
    gate = _region_gate(side, y, z, landmarks)
    # Normals facing away from the head identify the ear's exposed surface;
    # suppressing the opposite orientation avoids a mirrored backside imprint.
    angle = np.deg2rad(yaw)
    lateral = np.sign(x) * (n[:,0]*np.cos(angle) - n[:,2]*np.sin(angle))
    visible = lateral > 0
    active = (gate > 1e-5) & visible
    if not np.any(active):
        return out
    offset = _superior_recline(side[active], y[active], z[active], landmarks)
    u, w = _chart(y[active], z[active] + offset, landmarks)
    height = _cartilage_height(u, w, landmarks) * landmarks.height_scale
    eps = 0.018
    dy = eps / landmarks.y_radius
    dz = eps / landmarks.z_radius
    gy = (_cartilage_height(u + dy, w, landmarks) - _cartilage_height(u - dy, w, landmarks)) / (2 * eps)
    gz = (_cartilage_height(u, w + dz, landmarks) - _cartilage_height(u, w - dz, landmarks)) / (2 * eps)
    facing = _smooth(lateral[active] / .52)
    directional = (0.55 * gz - 0.76 * gy) / np.sqrt(1.0 + gy * gy + gz * gz)
    slope = 92.0 * directional
    # Bound both sides of the fold without outlining the entire rim.
    response = -64.0 * np.expm1(-np.abs(slope) / 64.0)
    fold_light = 10.0 * height + np.copysign(response, slope)
    out[active] += (gate[active] * facing * fold_light)[:, None] * np.array([1.0, 0.76, 0.56])
    return np.clip(out, 0.0, 255.0)
