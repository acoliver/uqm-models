"""Smooth bilateral cervical-section and lateral jaw-corner target field."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator


@dataclass(frozen=True)
class Profile:
    """Named anatomical anchors and normalized section widths in registered mm."""

    mastoid: tuple = (66.0, 1531.0, 25.0)
    sternoclavicular: tuple = (34.0, 1455.0, 9.0)
    section_profile: tuple = (
        (1495.0, 0.00), (1502.0, 0.34), (1510.0, 0.57),
        (1516.0, 0.66), (1522.0, 0.79), (1530.0, 1.00),
        (1540.0, 0.68), (1555.0, 0.00),
    )
    jaw_section_profile: tuple = (
        (1520.0, 0.00), (1530.0, 1.20), (1540.0, 1.50),
        (1550.0, 0.80), (1560.0, 0.62), (1565.0, 0.00),
    )
    neck_width: float = 6.8
    jaw_taper: float = 5.3
    jaw_corner: tuple = (61.0, 1540.0, 69.0)


COMMANDER = Profile()


def _smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _band(value, radius):
    return np.exp(-np.square(value / radius))


def field(vertices, profile=COMMANDER):
    """Return an extra active mask and smooth displacement for original vertices.

    The neck field follows a normalized posterior section profile between the
    SCM insertion and mastoid. A separate anterior gate tapers only the lateral
    jaw corners. Apply this field to the original carriage vertices and combine
    its mask/target with other cages before the common edge-strain relaxation.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    if not np.isfinite(vertices).all():
        raise ValueError("vertices must be finite")
    if len(profile.section_profile) < 2:
        raise ValueError("section_profile requires at least two stations")

    x, y, z = vertices.T
    side = np.abs(x)
    sections = np.asarray(profile.section_profile, dtype=np.float64)
    if (sections.ndim != 2 or sections.shape[1] != 2
            or not np.isfinite(sections).all()
            or np.any(np.diff(sections[:, 0]) <= 0.0)):
        raise ValueError("section_profile must contain finite, increasing (y, width) stations")

    # Ease the two endpoints into stationary skin without multiplying the
    # station curve by a second, steeper window.
    stations, widths = sections.T
    if widths[0] != 0 or widths[-1] != 0 or np.any(widths < 0):
        raise ValueError("nonnegative section weights must taper to zero at both ends")
    slopes = PchipInterpolator(stations, widths).derivative()(stations)
    slopes[[0, -1]] = 0
    spline = CubicHermiteSpline(stations, widths, slopes)
    normalized_width = spline(np.clip(y, stations[0], stations[-1]))
    neck_side = _smooth((side - 25.0) / 8.0) * _smooth((75.0 - side) / 9.0)
    # Project the long sternoclavicular-to-mastoid line onto the section.
    base, top = profile.sternoclavicular, profile.mastoid
    if top[1] <= base[1]:
        raise ValueError("mastoid station must be above the clavicle")
    along = _smooth((y - base[1]) / (top[1] - base[1]))
    neck_center = base[2] + (top[2] - base[2]) * along
    neck_depth = _band(z - neck_center, 36.0)
    neck_depth *= _smooth((z + 38.0) / 27.0) * _smooth((43.0 - z) / 14.0)
    neck = profile.neck_width * normalized_width * neck_side * neck_depth

    jaw_sections = np.asarray(profile.jaw_section_profile, dtype=np.float64)
    if (jaw_sections.ndim != 2 or jaw_sections.shape[1] != 2
            or len(jaw_sections) < 2 or not np.isfinite(jaw_sections).all()
            or np.any(np.diff(jaw_sections[:, 0]) <= 0.0)):
        raise ValueError("jaw_section_profile must contain finite, increasing (y, weight) stations")
    jaw_stations, jaw_weights = jaw_sections.T
    if jaw_weights[0] != 0 or jaw_weights[-1] != 0 or np.any(jaw_weights < 0):
        raise ValueError("nonnegative jaw weights must taper to zero at both ends")
    corner_x, corner_y, corner_z = profile.jaw_corner
    jaw_y_stations = jaw_stations + (corner_y - 1540.0)
    jaw_y = PchipInterpolator(jaw_y_stations, jaw_weights)(
        np.clip(y, jaw_y_stations[0], jaw_y_stations[-1]))
    jaw_side = _smooth((side - (corner_x - 26.0)) / 8.0)
    jaw_side *= _smooth(((corner_x + 17.0) - side) / 12.0)
    jaw_depth = _smooth((z - (corner_z - 41.0)) / 10.0)
    jaw_depth *= _smooth((corner_z + 27.0 - z) / 27.0)
    taper = profile.jaw_taper * jaw_y * jaw_side * jaw_depth

    displacement = np.zeros_like(vertices)
    displacement[:, 0] = np.sign(x) * (neck - taper)
    # A restrained axial component carries the posterior insertion toward the
    # mastoid without shifting the centerline nape or the anterior jaw plane.
    displacement[:, 2] = -0.12 * neck * along

    neck_active = (normalized_width > 1e-5) & (neck_side > 1e-5) & (neck_depth > 1e-5)
    jaw_active = (taper > 1e-5) & (profile.jaw_taper > 0.0)
    active = neck_active | jaw_active
    displacement[~active] = 0.0
    return active, displacement
