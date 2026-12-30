"""Check a ribbed patch and its transverse seam from two calibrated viewpoints."""

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def rectify(camera, image, x, y, z, placement):
    scale, rotation, center = placement
    local = np.stack(np.broadcast_arrays(x[None, :], y[:, None], z), axis=2)
    uv = camera.project(local * scale @ rotation.T + center)
    return cv.cvtColor(
        cv.remap(image, uv.astype("f"), None, cv.INTER_LINEAR), cv.COLOR_RGB2GRAY
    ).astype("f")


def periodic(profile):
    """Median pitch in samples, or zero for isolated edges and irregular texture."""
    peaks = find_peaks(profile, distance=6, prominence=4)[0]
    if len(peaks) < 5:
        return 0.0
    spacing = np.diff(peaks)
    pitch = np.median(spacing)
    if not 6 <= pitch <= 22 or np.mean(abs(spacing - pitch) <= 0.21 * pitch) < 0.75:
        return 0.0
    return float(pitch)


def strip(tile):
    # Require a coherent group of adjacent columns, not a single bright edge.
    smooth = gaussian_filter1d(tile, 2, axis=1)
    pitch = np.array([periodic(row) for row in smooth.T])
    good = np.flatnonzero(pitch)
    if not len(good):
        return None
    run = max(np.split(good, np.where(np.diff(good) > 10)[0] + 1), key=len)
    a, b = run[0], run[-1]
    step = np.median(pitch[run])
    if (
        len(run) < 0.25 * tile.shape[1]
        or len(run) < 0.65 * (b - a)
        or np.std(pitch[run]) > step * 0.2
    ):
        return None
    return a, b, step


def seam(tile, lo, hi, pitch):
    """Locate one unambiguous row of regularly spaced highlights."""
    brightness = gaussian_filter1d(np.minimum(tile, 80).mean(0), 1.5)
    peaks, props = find_peaks(brightness, prominence=3, distance=6, plateau_size=(1, 6))
    candidates = []
    for i, prom in zip(peaks, props["prominences"], strict=True):
        if lo < i < hi:
            # Specular highlights may lie just to either side of the seam.
            nearby = range(max(1, i - 3), min(tile.shape[1] - 1, i + 4))
            if any(
                abs(periodic(tile[:, j - 1 : j + 2].mean(1)) - pitch) < 0.22 * pitch for j in nearby
            ):
                candidates.append((prom, i))
    candidates.sort(reverse=True)
    if not candidates or (len(candidates) > 1 and candidates[1][0] > 0.7 * candidates[0][0]):
        return None
    return candidates[0][1]


def depth_at_seam(first, second, eye1, eye2, z):
    """Intersect two transverse lines of sight in the longitudinal section."""
    if min(eye1[2], eye2[2]) <= z:
        return None
    a = (eye1[0] - first) / (eye1[2] - z)
    b = (eye2[0] - second) / (eye2[2] - z)
    if abs(b - a) < 0.35:
        return None
    return float((second - first) / (b - a))
