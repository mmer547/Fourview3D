"""Recover a neutral, textured subject against light paper and soft cast shadows."""

import cv2 as cv
import numpy as np
from scipy import ndimage


def kernel(r):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * r + 1,) * 2)


def blurred_tag(tile, quad, pattern):
    x, y, w, h = cv.boundingRect(quad)
    if min(w, h) < 12 or h > tile.shape[0] or w > tile.shape[1]:
        return None
    shape = np.array([[0, 0], [60, 0], [60, 60], [0, 60]], "f") - 0.5
    template = cv.warpPerspective(
        pattern,
        cv.getPerspectiveTransform(shape, (quad - [x, y]).astype("f")),
        (w, h),
        borderValue=220,
    )
    blurred = cv.GaussianBlur(template, (0, 0), max(1, min(w, h) / 16))
    score = cv.matchTemplate(tile, blurred, cv.TM_CCOEFF_NORMED)
    _, peak, _, (a, b) = cv.minMaxLoc(score)
    if peak < 0.75:
        return None
    return cv.fillConvexPoly(np.zeros_like(tile), np.rint(quad + [a - x, b - y]).astype("i"), 1)


def refine(gray, chroma, white, printed, px, seed, original):
    """Compare colour segmentation with the supported edges of a filled texture mask."""
    k = int(np.clip(round(px * 0.5), 1, 10))
    g = gray.astype("f")
    detail = cv.blur(abs(g - cv.GaussianBlur(g, (0, 0), 1.4)), (5, 5))
    # Soft shadows can be as dark as the subject but lack high frequencies.
    strong = (detail > 2.65) | (gray < white * 0.105) | (gray > white + 25) | (chroma > 35)
    strong &= cv.dilate(printed, kernel(k + 1)) == 0
    scale = kernel(2 * k)
    filled = cv.morphologyEx(strong.astype("uint8"), cv.MORPH_CLOSE, scale)
    filled = ndimage.binary_fill_holes(filled).astype("uint8")
    cast = cv.blur(chroma.astype("f"), (5, 5))
    shadow = (cast > 8) & (cast < 30) & (gray < white * 0.68) & (detail < 2.2)
    filled[shadow] = 0
    clean = cv.morphologyEx(filled, cv.MORPH_OPEN, scale)
    _, core = seed(clean)
    if core is None:
        return original
    # The blur window adds a narrow halo to either side of each transition.
    mask = cv.erode(ndimage.binary_fill_holes(core).astype("uint8"), kernel(3))
    if mask.sum() < gray.size * 0.001:
        return original
    if original is None:
        return mask

    def support(a):
        band = cv.morphologyEx(a, cv.MORPH_GRADIENT, kernel(1)) > 0
        return np.minimum(detail[band], 6).mean()

    before, after = original.sum(), mask.sum()
    overlap = np.count_nonzero(mask & original)
    if overlap < 0.5 * min(before, after) or overlap > 0.94 * (before + after - overlap):
        return original
    # Prefer the conservative colour mask in close calls. Allow a larger,
    # supported region when colour alone found just one of several panels.
    gain = support(mask) - support(original)
    if (
        (gain > -0.5 and shadow[original > 0].mean() - shadow[mask > 0].mean() > 0.015)
        or gain > 0.3
        or (gain > -0.35 and after > before * 1.35 and overlap > 0.78 * before)
    ):
        return mask
    return original


def contact_shadow(gray, mask, camera):
    """Follow a smooth, darkening ramp to contact on an upright, oblique view."""
    up = camera.R[:2, 2]
    if -up[1] < 0.6 or abs(up[0]) > 0.18:
        return mask
    px = np.clip(camera.f / camera.t[2], 1, 14)
    r = min(int(px * 8 * (-up[1])), gray.shape[0])
    bottom = len(mask) - 1 - mask[::-1].argmax(axis=0)
    xs = np.flatnonzero((bottom >= r) & mask.any(0))
    if not xs.size:
        return mask
    gray = cv.GaussianBlur(gray.astype("f"), (0, 0), 1.6)
    ys = bottom[xs] - np.arange(r)[:, None]
    a = gray[ys, xs]
    level = a.min(0) + np.minimum(a.min(0) * 0.25 + 1.5, 5)
    stop = np.maximum(0, (a <= level).argmax(0) - 4)
    # A sudden intensity rise or leaving the object breaks the shadow hypothesis.
    diff = np.maximum(0, np.diff(a, axis=0))
    ramp = np.max(np.where(np.arange(1, r)[:, None] < stop, diff, 0), axis=0)
    cut = np.zeros(len(bottom))
    valid = (
        (a.min(0) < 19)
        & (ramp < 1.3)
        & (np.cumprod(mask[ys, xs], axis=0)[stop, np.arange(len(xs))] > 0)
    )
    cut[xs] = np.where(valid, stop, 0)
    cut = ndimage.gaussian_filter1d(ndimage.median_filter(cut, int(px * 4) + 1), px * 1.3)
    out = mask.copy()
    out[np.arange(len(mask))[:, None] > (bottom - cut)[None, :]] = 0
    out = cv.morphologyEx(out, cv.MORPH_CLOSE, kernel(round(1.5 * px)))
    return out if out.sum() > 0.8 * mask.sum() else mask
