"""Quantitative image readback for hair-scale texture and directional structure.

The three RMS values are masked RMS amplitudes of separated luminance bands:
sub-drawing-pixel/fine detail (Gaussian sigma 0.5 to 1.4 px), locks (1.4 to
4 px), and broad mass (4 to 9 px). They measure contrast, not semantic hair
quality or likeness. ``coherence`` is the energy-weighted local structure-
tensor anisotropy, from 0 (locally isotropic) to 1 (one dominant direction).
``diversity_deg`` is the axial circular standard deviation of neighborhood
orientations, from 0 to 90 degrees; it measures directional spread between
neighborhoods and treats angles separated by 180 degrees as equivalent.

All filtering uses normalized convolution over the supplied interior mask.
This prevents pixels outside the mask from contributing, though it cannot
recover information absent near the contour and does not remove illumination,
shading, or non-hair texture inside the mask. Inputs are drawing-scale RGB
arrays in 0..255 and same-sized boolean masks.
"""

import numpy as np
from scipy import ndimage


def _masked_gaussian(image, mask_weights, sigma):
    """Blur only known samples, renormalizing around missing mask pixels."""
    weights = ndimage.gaussian_filter(mask_weights, sigma=sigma, mode="constant", cval=0.0)
    values = ndimage.gaussian_filter(image * mask_weights, sigma=sigma, mode="constant", cval=0.0)
    return np.divide(values, weights, out=np.zeros_like(values), where=weights > 1e-12)


def _masked_rms(values, mask):
    samples = values[mask]
    if samples.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    return 0.0 if rms < 1e-14 else rms


def _orientation_metrics(image, mask_weights):
    smooth = _masked_gaussian(image, mask_weights, 1.4)
    gy, gx = np.gradient(smooth)
    # Gradients identify the normal; adding pi/2 gives the hair-line tangent.
    jxx = _masked_gaussian(gx * gx, mask_weights, 3.0)
    jyy = _masked_gaussian(gy * gy, mask_weights, 3.0)
    jxy = _masked_gaussian(gx * gy, mask_weights, 3.0)
    trace = jxx + jyy
    anisotropy = np.divide(
        np.hypot(jxx - jyy, 2.0 * jxy), trace,
        out=np.zeros_like(trace), where=trace > 1e-12,
    )
    valid = mask_weights > 0.5
    energy = trace[valid]
    if not energy.size or not np.any(energy > 1e-12):
        return 0.0, 0.0

    coherence = float(np.average(anisotropy[valid], weights=np.maximum(energy, 1e-12)))
    # Use local tensor angles and energy-weighted axial vectors. Doubling the
    # angle maps the unoriented line axis onto a conventional circular angle.
    local_angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    local_strength = np.minimum(anisotropy, 1.0) * trace
    vectors = local_strength[valid] * np.exp(2j * local_angle[valid])
    total_weight = float(np.sum(local_strength[valid]))
    if total_weight <= 1e-12:
        return coherence, 0.0
    resultant = min(1.0, abs(np.sum(vectors)) / total_weight)
    spread = min(np.pi / 2.0, np.sqrt(max(0.0, -2.0 * np.log(max(resultant, 1e-12)))) / 2.0)
    return coherence, float(np.degrees(spread))


def measure(rgb, mask):
    """Return deterministic, JSON-safe scalar hair readback diagnostics.

    ``rgb`` must have real shape (height>=2, width>=2, 3), finite values in 0..255;
    ``mask`` must be a same-sized boolean array with at least one true pixel.
    The documented drawing-scale range is 263x305, but other dimensions are
    accepted so crops and test fixtures can use the same measurements.
    """
    image = np.asarray(rgb)
    region = np.asarray(mask)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 2 or np.iscomplexobj(image):
        raise ValueError("rgb must have real shape (height>=2, width>=2, 3)")
    if region.dtype != np.bool_ or region.shape != image.shape[:2]:
        raise ValueError("mask must be a same-sized boolean array")
    if not np.any(region):
        raise ValueError("mask must contain at least one pixel")
    if not np.issubdtype(image.dtype, np.number) or not np.all(np.isfinite(image)):
        raise ValueError("rgb must contain finite numeric values")
    if np.any(image < 0) or np.any(image > 255):
        raise ValueError("rgb values must be in 0..255")

    rgb_float = image.astype(np.float64, copy=False)
    luminance = (0.2126 * rgb_float[..., 0] + 0.7152 * rgb_float[..., 1]
                 + 0.0722 * rgb_float[..., 2]) / 255.0
    weights = region.astype(np.float64)
    fine = _masked_gaussian(luminance, weights, 0.5) - _masked_gaussian(luminance, weights, 1.4)
    locks = _masked_gaussian(luminance, weights, 1.4) - _masked_gaussian(luminance, weights, 4.0)
    mass = _masked_gaussian(luminance, weights, 4.0) - _masked_gaussian(luminance, weights, 9.0)
    coherence, diversity = _orientation_metrics(luminance, weights)
    result = {
        "fine_rms": _masked_rms(fine, region),
        "lock_rms": _masked_rms(locks, region),
        "mass_rms": _masked_rms(mass, region),
        "coherence": coherence,
        "diversity_deg": diversity,
    }
    return {key: float(value) if np.isfinite(value) else 0.0 for key, value in result.items()}


def crest(mask, run=3):
    """First row of sustained vertical coverage in each column, NaN for gaps."""
    a = np.asarray(mask)
    if a.ndim != 2 or a.dtype != bool or not isinstance(run, int) or not 1 <= run <= len(a):
        raise ValueError('expected a 2D boolean mask and valid positive run')
    windows = np.lib.stride_tricks.sliding_window_view(a, run, axis=0)
    full = windows.all(axis=-1)
    return np.where(full.any(axis=0), full.argmax(axis=0), np.nan)
