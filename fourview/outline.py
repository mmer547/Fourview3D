"""Sub-pixel contour estimates in pixel centres. Avoid smoothing across corners."""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def fair(q):
    if len(q) < 12 or not np.array_equal(q[0], q[-1]):
        return q
    x = q[:-1]

    # Cancel the leading curvature bias of a Gaussian on a smooth arc.
    def blur(s):
        return gaussian_filter1d(x, s, axis=0, mode="wrap")

    shift = (4 * blur(1.5) - blur(3.0)) / 3 - x
    length = np.linalg.norm(shift, axis=1)
    adjusted = x + shift * np.minimum(1, 0.42 / np.maximum(length, 1e-6))[:, None]
    return np.vstack([adjusted, adjusted[:1]])


def uniform(q, n):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, arc[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, arc, v) for v in q.T])


def rounded_support(n):
    """Include both endpoints at each octant so a flat face has four contacts."""
    a, b = np.meshgrid(*([np.linspace(0, np.pi / 2, n)] * 2), indexing="ij")
    unit = np.stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)], axis=-1).reshape(-1, 3)
    signs = np.repeat(np.array(list(np.ndindex(2, 2, 2))) * 2.0 - 1, len(unit), axis=0)
    return signs, signs * (np.tile(unit, (8, 1)) - 1.0)


def contrast_mask(delta, threshold):
    """Locate the midpoint of high-contrast edges, retaining low contrast detail."""
    import cv2 as cv

    gain = cv.dilate(delta.astype("f"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
    mask = delta > threshold
    # Only reconsider pixels next to background. Preserve texture inside the subject.
    boundary = cv.erode(mask.astype("uint8"), np.ones((3, 3), np.uint8)) == 0
    return mask & (~boundary | (delta > np.minimum(0.46 * gain, threshold * 3.5)))
