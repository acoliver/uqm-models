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
    radial = np.sqrt((u / 1.06) ** 2 + (w / 1.02) ** 2)
    plate = 0.62 * _gauss(u, 0.92) * _gauss(w, 0.92)
    helix_width = 0.105 + 0.025 * _smooth((u + 0.4) / 1.1)
    helix = 1.85 * _gauss(radial - 0.88, helix_width)
    helix *= _smooth((1.12 - radial) / 0.20)
    # Roll the superior helix posteriorly without moving its attachment into the skull.
    helix *= 1.0 + landmarks.helix_roll * np.clip(u, -1.0, 1.0)
    helix *= 1.0 - 0.78 * _gauss(u + 0.49, 0.13) * _gauss(w - 0.48, 0.15)

    # Conchal floor, asymmetrically curved antihelix stem and two crura.
    concha = -1.12 * _gauss(u + 0.06, 0.38) * _gauss(w - 0.01, 0.40)
    stem_curve = 0.22 + 0.035 * u + 0.055 * u ** 2 + 0.025 * u ** 3
    stem = 1.45 * _gauss(w - stem_curve, 0.105) * _gauss(u + 0.15, 0.62)
    split = _smooth((u - 0.02) / 0.32)
    crus_a = 1.18 * _gauss(w - (0.42 - 0.60 * (u - 0.04)), 0.095)
    crus_a *= _gauss(u - 0.48, 0.38) * split
    crus_b = 1.08 * _gauss(w - (-0.16 + 0.38 * (u - 0.04)), 0.090)
    crus_b *= _gauss(u - 0.48, 0.37) * split
    fossa = -0.66 * _gauss(u - 0.32, 0.30) * _gauss(w - 0.01, 0.22)
    scapha = -0.48 * _gauss(u - 0.35, 0.50) * _gauss(w - 0.65, 0.18)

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


def field(v, landmarks=DEFAULT):
    """Return ``(mask, delta)`` for a bilateral cartilage relief over vertices."""
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("v must have shape (N, 3)")
    if not np.isfinite(v).all():
        raise ValueError("v must contain only finite coordinates")
    x, y, z = v.T
    side = np.abs(x)
    u, w = _chart(y, z, landmarks)
    gate = _region_gate(side, y, z, landmarks)
    profile = _cartilage_height(u, w, landmarks) * landmarks.height_scale
    # Taper the vertical/lateral plate edges and leave the far side unmodified.
    profile *= gate
    rim_recline = 2.5 * gate * _gauss(np.sqrt(u * u + w * w) - 0.88, 0.28)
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
    displacement[:, 2] = 0.20 * w * np.maximum(profile, 0.0) * gate
    # The lower attachment rises into the cheek while the unsupported tip
    # hangs below it. The lobe extends beyond the cartilage footprint.
    lower = _gauss(y - landmarks.center_y + 28, 8) * _gauss(z - landmarks.center_z - 11, 11)
    lower *= _smooth((side - landmarks.inner_x) / 6) * _smooth((landmarks.outer_x-side)/8)
    lower *= _smooth((y-landmarks.center_y+37)/6) * _smooth((landmarks.center_z+27-z)/6)
    tip = _smooth((side-landmarks.inner_x-8)/7)
    displacement[:, 1] += (3.9 - 8.4 * tip) * lower
    displacement[:, 0] += np.sign(x) * (2.5 * tip - 1.25 - 2.0) * lower
    mask = ((side > landmarks.inner_x) & (side < landmarks.outer_x)
            & (y > landmarks.center_y - 31.0) & (y < landmarks.center_y + 31.0)
            & (z > landmarks.center_z - 22.0) & (z < landmarks.center_z + 22.0)
            & (gate > 1e-5))
    mask |= lower > 0.001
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
    u, w = _chart(y[active], z[active], landmarks)
    height = _cartilage_height(u, w, landmarks) * landmarks.height_scale
    eps = 0.018
    dy = eps / landmarks.y_radius
    dz = eps / landmarks.z_radius
    gy = (_cartilage_height(u + dy, w, landmarks) - _cartilage_height(u - dy, w, landmarks)) / (2 * eps)
    gz = (_cartilage_height(u, w + dz, landmarks) - _cartilage_height(u, w - dz, landmarks)) / (2 * eps)
    facing = _smooth(lateral[active] / .52)
    directional = (0.55 * gz - 0.76 * gy) / np.sqrt(1.0 + gy * gy + gz * gz)
    slope = 64.0 * directional
    positive_shoulder = 80.0 * -np.expm1(-np.maximum(slope, 0.0) / 80.0)
    fold_light = 13.0 * height + np.minimum(slope, 0.0) + positive_shoulder
    out[active] += (gate[active] * facing * fold_light)[:, None] * np.array([1.0, 0.76, 0.56])
    return np.clip(out, 0.0, 255.0)
