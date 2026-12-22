"""Experimental color-based iris suppression for centered still photographs.

The additive model assumes nearly neutral reflected light. Shared colors are
ambiguous. Keep the original image available for comparison.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .separation import _weight, encode, fit, linear


@dataclass(frozen=True)
class IrisViews:
    standard: np.ndarray
    color: np.ndarray
    standard_reason: str
    color_reason: str


def compare_iris(rgb, radius):
    """Compare the standard and color estimates on a square, centered RGB crop.

    Use floating-point sRGB in [0, 1] with a margin around the iris. A skipped
    estimate returns the original values. See docs/iris-color.md for examples.
    """
    rgb = np.asarray(rgb)
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] != rgb.shape[1]
            or not np.issubdtype(rgb.dtype, np.floating) or not rgb.size
            or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1):
        raise ValueError("Expected a square floating-point RGB crop in [0, 1]")
    if not np.isfinite(radius) or not 0 < radius <= len(rgb) / 2:
        raise ValueError("Iris radius must be positive and fit inside the crop")
    image = rgb.astype(np.float32, copy=False)
    model = fit([image], radius)
    standard = model.subtract(image, radius)
    color, reason = _suppress(image, radius, model.report)
    return IrisViews(standard, color, model.report["reason"], reason)


def _suppress(image, radius, report):
    # Reuse the pupil geometry even when a bright reflection makes the
    # standard intensity model decline the image.
    if "pupil" not in report:
        return image, report["reason"]
    dx, dy, pupil = report["pupil"]
    if not .155 < pupil < .595:
        return image, "pupil size outside fitted range"
    if report["edge"] <= .03 or report["support"] <= .52:
        return image, "weak pupil boundary"

    n = len(image)
    y, x = (np.indices((n, n), dtype=np.float32) - (n-1) / 2) / radius
    outer = np.hypot(x, y)
    dist = np.hypot(x-dx, y-dy)
    # Favor lateral samples away from the pupil, lids and bright glints.
    side = (dist > pupil+.06) & (dist < .85) & (np.abs(y) < .48) & (outer < .87)
    obs = linear(image)
    samples = obs[side]
    if len(samples) < 10:
        return image, "too few iris samples"
    brightness = samples.mean(-1)
    low, mid, high, cap = np.quantile(brightness, [.10, .48, .72, .78]).astype(np.float32)
    samples = samples[(brightness > low) & (brightness < high)]
    if len(samples) < 10:
        return image, "too little variation"
    pigment = np.median(samples / (samples.mean(-1, keepdims=True)+1e-6), axis=0)
    if pigment.mean() < 1e-6:
        return image, "iris too dark"
    pigment /= pigment.mean()
    axis = pigment - 1
    magnitude = np.linalg.norm(axis)
    if magnitude < .14:
        return image, "indistinct iris color"

    def smooth(field):
        # The pigment map can be coarse. Apply the correction at input resolution.
        size = min(180, n)
        small = cv2.resize(field, (size, size), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), .083 * radius * size / n)
        return cv2.resize(small, (n, n), interpolation=cv2.INTER_LINEAR)

    blurred = cv2.GaussianBlur(obs, (0, 0), max(.68, .003 * radius))
    level = blurred.mean(-1)
    strength = (blurred @ axis) / (magnitude**2 * (level+.001))
    gate = _weight((strength-.64)/.25) * _weight((dist-pupil+.01)/.09)
    gate *= _weight((1.02-outer)/.1) * _weight(level/.02)
    weighted = blurred / (level+.00001)[..., None] * gate[..., None]
    local = (smooth(weighted) + .06*pigment) / (smooth(gate)+.06)[..., None]

    # Estimate the contribution along the local pigment direction. Fade the
    # correction out across the pupil boundary and at the outer edge.
    chroma = local - 1
    projection = (blurred*chroma).sum(-1) / np.maximum((chroma**2).sum(-1), .05)
    slope = projection / (level+.00025)
    weight = _weight((dist-pupil+.085)/.09) * _weight((1.012-outer)/.052)
    fraction = (1 - (1-np.clip(slope, 0, 1))**1.06) * .97 * weight

    # Bound the subtraction on bright areas and damp color noise in deep shadows.
    value = obs.mean(-1)
    floor = np.minimum(value*.80, mid)
    bright = _weight((value/(mid+.0001)-1.08)/.57)
    fraction = np.maximum(fraction, weight*bright*floor/(value+.0002)*.81)
    fraction = np.minimum(fraction, weight*cap/(value+.0002))
    residual = obs - (value*fraction)[..., None]*local
    mean = (value*(1-fraction))[..., None]
    result = mean + (residual-mean)*((1-fraction)**1.4)[..., None]
    return np.where((fraction > 0)[..., None], encode(result), image), "estimated"
