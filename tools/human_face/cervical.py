"""Smooth bilateral cervical-section and lateral jaw-corner target field."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator


@dataclass(frozen=True)
class Profile:
    """Named anatomical anchors and normalized section widths in registered mm."""

    mastoid: tuple = (66.0, 1531.0, 25.0)
    sternoclavicular: tuple = (34.0, 1455.0, 9.0)
    jaw_corner: tuple = (61.0, 1540.0, 69.0)
    section_profile: tuple = (
        (1470.0, 0.00), (1482.0, 0.20), (1495.0, 0.45),
        (1505.0, 0.50), (1516.0, 0.56), (1523.0, 0.75),
        (1530.0, 1.00), (1540.0, 0.68), (1555.0, 0.00),
    )
    neck_width: float = 6.8
    jaw_taper: float = 5.3
    jaw_section_profile: tuple = (
        (1520.0, 0.00), (1530.0, 1.20), (1540.0, 1.50),
        (1550.0, 0.80), (1560.0, 0.62), (1565.0, 0.00),
    )
    lower_neck_relief: float = 0.0


COMMANDER = Profile()


def _smooth(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _band(value, radius):
    return np.exp(-np.square(value / radius))


def _section_interpolator(sections):
    sections = np.asarray(sections, dtype=np.float64)
    if (sections.ndim != 2 or sections.shape[1] != 2 or len(sections) < 2
            or not np.isfinite(sections).all()
            or np.any(np.diff(sections[:, 0]) <= 0.0)):
        raise ValueError("sections must contain finite, increasing (y, weight) stations")
    stations, weights = sections.T
    if weights[0] != 0 or weights[-1] != 0 or np.any(weights < 0):
        raise ValueError("nonnegative section weights must taper to zero at both ends")
    slopes = PchipInterpolator(stations, weights).derivative()(stations)
    slopes[[0, -1]] = 0.0
    return CubicHermiteSpline(stations, weights, slopes)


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
    # Both section families meet stationary skin at their endpoints.
    sections = np.asarray(profile.section_profile, dtype=np.float64)
    spline = _section_interpolator(sections)
    stations = sections[:, 0]
    normalized_width = spline(np.clip(y, stations[0], stations[-1]))
    # Keep the inferior extension lateral to the throat at the collar.
    inner = 25.0 + 17.0 * _smooth((1495.0 - y) / 15.0)
    neck_side = _smooth((side - inner) / 8.0) * _smooth((75.0 - side) / 9.0)
    # Project the long sternoclavicular-to-mastoid line onto the section.
    base, top = profile.sternoclavicular, profile.mastoid
    if top[1] <= base[1]:
        raise ValueError("mastoid station must be above the clavicle")
    along = _smooth((y - base[1]) / (top[1] - base[1]))
    neck_center = base[2] + (top[2] - base[2]) * along
    neck_depth = _band(z - neck_center, 36.0)
    neck_depth *= _smooth((z + 38.0) / 27.0) * _smooth((43.0 - z) / 14.0)
    neck = profile.neck_width * normalized_width * neck_side * neck_depth
    # A compact inward correction eases the lower-side contour without
    # changing the shoulder, jaw, or the default fitted silhouette.
    relief_y = _smooth((y - 1504.0) / 16.0) * _smooth((1540.0 - y) / 18.0)
    relief_z = _smooth((z + 8.0) / 12.0) * _smooth((45.0 - z) / 12.0)
    lower_neck_relief = (np.clip(profile.lower_neck_relief, 0., 3.) * relief_y * relief_z
                         * neck_side * neck_depth)

    jaw_sections = np.asarray(profile.jaw_section_profile, dtype=np.float64)
    jaw_spline = _section_interpolator(jaw_sections)
    jaw_stations = jaw_sections[:, 0]
    corner_x, corner_y, corner_z = profile.jaw_corner
    jaw_y = jaw_spline(np.clip(y - (corner_y - 1540.0), jaw_stations[0], jaw_stations[-1]))
    jaw_side = _smooth((side - (corner_x - 26.0)) / 8.0)
    jaw_side *= _smooth(((corner_x + 17.0) - side) / 12.0)
    jaw_depth = _smooth((z - (corner_z - 41.0)) / 10.0)
    jaw_depth *= _smooth((corner_z + 27.0 - z) / 27.0)
    taper = profile.jaw_taper * jaw_y * jaw_side * jaw_depth

    displacement = np.zeros_like(vertices)
    displacement[:, 0] = np.sign(x) * (neck - taper - lower_neck_relief)
    # A restrained axial component carries the posterior insertion toward the
    # mastoid without shifting the centerline nape or the anterior jaw plane.
    displacement[:, 2] = -0.12 * neck * along

    neck_active = (normalized_width > 1e-5) & (neck_side > 1e-5) & (neck_depth > 1e-5)
    jaw_active = (taper > 1e-5) & (profile.jaw_taper > 0.0)
    active = neck_active | jaw_active
    displacement[~active] = 0.0
    return active, displacement
