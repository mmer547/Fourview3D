"""Interior evidence on a rectified, piecewise planar vehicle flank."""

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks
from scipy.spatial import ConvexHull


def surface(stations, x, z):
    # Intersect each convex span with a transverse ray at (x,z).
    spans = []
    for first, second in zip(stations, stations[1:], strict=False):
        hull = ConvexHull(np.vstack([first, second]))
        a, b, d, e = hull.equations.T
        slopes = b > 1e-6
        y = np.min(
            -(a[slopes] * x[..., None] + d[slopes] * z[..., None] + e[slopes]) / b[slopes], axis=-1
        )
        spans.append(np.where((x >= first[0, 0]) & (x <= second[0, 0]), y, 0))
    return np.maximum.reduce(spans)


def wheel_pair(gray, x, z, s, level):
    """Require two sustained, similarly tall dark arches straddled by bright paint."""
    dark = gaussian_filter(gray.astype("f"), 1.25) < level
    radius = s[5]
    found = []
    for axle in s[6:8]:
        center = np.searchsorted(x, axle)
        rows = []
        for height, row in zip(z, dark, strict=True):
            if not radius < height < s[3] + 2 or not row[center]:
                continue
            bright = np.flatnonzero(~row)
            start, end = bright[bright < center], bright[bright > center]
            if not len(start) or not len(end):
                continue
            lo, hi = x[start[-1]], x[end[0]]
            mid = (lo + hi) * 0.5
            if 0.75 * radius < hi - lo < 2.65 * radius and abs(mid - axle) < 0.45 * radius:
                rows.append((height, mid))
        if len(rows) < 10:
            return None
        height, center = np.transpose(rows)
        if np.std(center) > 0.18 * radius or np.max(np.abs(np.diff(height))) > 1:
            return None
        found.append([np.percentile(height, 95), np.median(center)])
    heights, axes = np.transpose(found)
    # The outer arch contains a gap and lip in addition to the tyre.
    estimate = heights.mean() / 2.25
    if np.ptp(heights) > 0.4 * radius or not 0.72 * radius < estimate < 1.15 * radius:
        return None
    return np.r_[estimate, axes]


def detect(cameras, views, placement, stations, s):
    scale, R, t = placement
    eyes = (np.array([c.eye for c in cameras]) - t) @ R
    lateral = eyes[:, 1] / np.linalg.norm(eyes, axis=1)
    j = int(abs(lateral).argmax())
    if abs(lateral[j]) < 0.8:
        return None
    x = np.arange(stations[0][0, 0], stations[-1][0, 0], 0.125)
    z = np.arange(s[1], 0, -0.125)
    xx, zz = np.meshgrid(x, z)
    yy = surface(stations, xx, zz)
    pts = np.stack([xx, np.sign(lateral[j]) * yy, zz], axis=-1)
    uv = cameras[j].project(pts * scale @ R.T + t).astype("f")
    patch = cv.remap(views[j][0], uv, None, cv.INTER_LINEAR)
    gray = cv.cvtColor(patch, cv.COLOR_RGB2GRAY)
    body = gray[(zz > s[2] + 2) & (zz < s[3]) & (xx > s[6]) & (xx < s[7])]
    if not body.size or np.median(body) < 75:
        return None
    level = np.clip(np.percentile(body, 75) * 0.38, 25, 90)
    pair = wheel_pair(gray, x, z, s, level)
    # Narrow vertical valleys must be supported through the middle of the door.
    band = gray[(z > s[2] + s[5] * 0.7) & (z < s[3] - 1)].astype("f")
    if len(band) < 16:
        return None
    band = gaussian_filter(band, 0.6)
    contrast = 0.5 * (band[:, 8:] + band[:, :-8]) - band[:, 4:-4]
    peaks = find_peaks(np.median(contrast, axis=0), distance=18, height=12)[0] + 4
    lines = x[peaks]
    lines = lines[(lines > s[6] + 0.7 * s[5]) & (lines < s[7] - 0.7 * s[5])]
    if not 2 <= len(lines) <= 5:
        lines = np.empty(0)

    def level_at(i):
        return np.interp(xx, [p[0, 0] for p in stations], [p[i, 2] for p in stations])

    window = (gray < level) & (zz > level_at(1) + 0.8) & (zz < level_at(2) - 1) & (xx < s[7] - s[5])
    mask = cv.morphologyEx(window.astype("uint8"), cv.MORPH_CLOSE, np.ones((7, 7), "uint8"))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((5, 5), "uint8"))
    glass = []
    for path in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        hull = cv.convexHull(path)
        if cv.contourArea(path) < max(500, 0.72 * cv.contourArea(hull)):
            continue
        u, v = cv.approxPolyDP(hull, 4, True)[:, 0].T
        if len(u) >= 3 and np.ptp(x[u]) > s[5] and np.ptp(z[v]) > 2:
            glass.append(np.column_stack((x[u], z[v])))
    return j, pair, lines, glass


def engrave(body, s, lines, glass):
    """Symmetric, shallow indications. Never turn a reflection into a through-hole."""
    from manifold3d import Manifold

    w, h, f, b = s[:4]
    panels = Manifold()
    for perimeter in glass:
        panels += Manifold.hull_points(
            np.array([[x, y, z] for x, z in perimeter for y in [-w - 1, w + 1]])
        )
    for line in lines:
        panels -= Manifold.cube((0.8, 2 * w + 2, h + 2)).translate((line - 0.4, -w - 1, 0))
        if b > f + 3:
            panels += Manifold.cube((0.22, 2 * w + 2, b - f - 2)).translate(
                (line - 0.11, -w - 1, f + 1.5)
            )
    core = body.translate((0, -0.45, 0)) ^ body.translate((0, 0.45, 0))
    return body - (panels - core)
