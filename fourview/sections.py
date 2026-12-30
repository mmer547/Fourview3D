"""Fit a straight tangent and a circular transition on rectified sections."""

import numpy as np


def corner_radii(photo, u, z, width, height):
    """Fit support functions rather than circles through noisy contour pixels.

    In local coordinates with tangent edges at zero, a fillet of radius r
    has support r (1 - cos(a) - sin(a)). Ignore occluded and skewed corners.
    """
    unit = min(width, height)
    t = np.linspace(-0.36, 0.38, 129)
    q = -np.linspace(0.23, 0.35, 23)[:, None]
    theta = np.linspace(0.28, 1.29, 15)[:, None]
    cos, sin = np.cos(theta), np.sin(theta)
    radii = []
    for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):

        def sample(a, b, sx=sx, sy=sy):
            return (
                photo.sample(
                    u + sx * (width / 2 + unit * a),
                    0,
                    z + sy * (height / 2 + unit * b),
                    mask=True,
                )
                > 127
            )

        def tangent(a, b):
            strip = sample(a, b)
            good = strip[:, 0] & ~strip[:, -1]
            if good.sum() < 0.7 * len(strip):
                return
            hits = t[np.argmin(strip[good], axis=1)]
            if np.std(hits) < 0.03 and abs(np.median(hits)) < 0.15:
                return np.median(hits) - 0.5 * (t[1] - t[0])

        x, y = tangent(t[None], q), tangent(q, t[None])
        if x is None or y is None:
            continue
        rows, cols = np.nonzero(sample(x + t[None, :], y + t[:, None]))
        if not len(rows):
            continue
        support = (cos * t[cols] + sin * t[rows]).max(axis=1)
        roots = -support / (cos[:, 0] + sin[:, 0] - 1)
        r = float(np.median(roots))
        if np.std(roots) < 0.032 and -0.06 < r < 0.34:
            radii.append(max(0.0, r) * unit)
    return radii


def repeated_radius(photos, spans, thick):
    measurements = []
    for rim, lo, hi, _, width, *_ in spans:
        p = photos[rim.image]
        xyz = rim.lift(p.camera, p.frame.origin[rim.axis])
        x, _, z = p.frame.local(xyz).mean(axis=0)
        values = corner_radii(p, x, z, width, hi - lo)
        if len(values) >= 2:
            measurements.append(np.median(values))
    if len(measurements) < 2:
        return 0.0
    r = float(np.median(measurements))
    if r < 0.055 * thick or np.median(np.abs(np.array(measurements) - r)) > 0.35 * r:
        return 0.0
    return min(0.30 * thick, r)


def fillet_solid(width, height, length, radius):
    """Sweep a rounded rectangle along the local depth axis."""
    from manifold3d import CrossSection

    core = CrossSection.square((width - 2 * radius, height - 2 * radius), center=True)
    section = core.offset(radius, circular_segments=32)
    return section.extrude(length).rotate((-90, 0, 0))


def supports(views, cameras):
    """Lift silhouette support lines to tangent planes, also for pinhole views."""
    import cv2 as cv

    a = np.arange(96) * np.pi / 48
    normals = np.column_stack([np.cos(a), np.sin(a)])
    rows = []
    for (_, mask), c in zip(views, cameras, strict=True):
        pts = cv.findNonZero(mask)
        if pts is None:
            return
        hull = cv.convexHull(pts)[:, 0]
        if len(hull) < 4 or mask.sum() < 0.95 * cv.contourArea(hull):
            return
        uv = hull - (np.array(mask.shape[::-1]) - 1) / 2
        h = (normals @ uv.T).max(axis=1) + 0.5
        n = np.column_stack([normals, h / c.f]) @ c.R
        rows.append(
            np.column_stack([n, (h - normals @ c.offset) / c.m])
            / np.linalg.norm(n, axis=1)[:, None]
        )
    return np.vstack(rows)


def rounded_body(half, ball, disk, axis, center):
    """Sum of a cuboid, a ball and a circular disk. All dimensions are radii."""
    from manifold3d import Manifold

    from .edges import Frame, convert

    i, j = (axis + 1) % 3, (axis + 2) % 3
    beta = np.linspace(0, np.pi / 2, 13)
    alpha = np.linspace(0, np.pi / 2, 9) if ball else np.array([0.0])
    r = disk + ball * np.cos(alpha[:, None])
    x = half[i] + r * np.cos(beta)
    y = half[j] + r * np.sin(beta)
    z = half[axis] + ball * np.sin(alpha[:, None])
    octant = np.column_stack([t.ravel() for t in np.broadcast_arrays(x, y, z)])
    signs = np.array(list(np.ndindex(2, 2, 2))) * 2 - 1
    points = (octant[:, None] * signs).reshape(-1, 3)[:, np.argsort([i, j, axis])]
    frame = Frame(center, np.eye(3), np.ptp(points, axis=0))
    return convert(Manifold.hull_points(points), frame)


def convex_candidate(mesh, views, cams, *, ground=False):
    """Fit core lengths, plane position and both fillet radii jointly.

    The support of the Minkowski sum is linear in all these quantities.
    Compare different extrusion axes, never infer concavities from this fit.
    """
    from scipy.optimize import lsq_linear

    if mesh.euler_number != 2:
        return
    data = supports(views, cams)
    if data is None:
        return
    n, h = data[:, :3], data[:, 3]
    scale = max(mesh.extents)
    best = None
    for axis in range(3):
        mat = np.column_stack(
            [
                n,
                abs(n),
                np.ones(len(h)),
                np.linalg.norm(np.delete(n, axis, axis=1), axis=1),
            ]
        )
        # Camera displacement must not be mistaken for a large radius.
        if np.linalg.cond(mat) > 500:
            continue
        weights = np.ones(len(h))
        for _ in range(3):
            M = mat * weights[:, None]
            y = h * weights
            if ground:
                constraint = np.array([0, 0, 1, 0, 0, -1, -1, -float(axis != 2)])
                M = np.vstack([M, len(h) * constraint])
                y = np.r_[y, 0.0]
            result = lsq_linear(M, y, bounds=(np.r_[[-np.inf] * 3, np.zeros(5)], np.inf))
            x = result.x
            err = np.abs(mat @ x - h)
            weights = 1 / np.sqrt(1 + (err / (0.006 * scale)) ** 2)
        cost = np.mean(np.minimum(err, 0.03 * scale))
        if best is None or cost < best[0]:
            best = cost, axis, x
    if best is None or best[0] > 0.009 * scale:
        return
    cost, axis, x = best
    center = x[:3]
    half = x[3:6]
    ball, disk = map(float, x[6:])
    if ball < 0.008 * scale:
        half += ball
        ball = 0.0
    if disk < 0.008 * scale:
        half += disk * (np.arange(3) != axis)
        disk = 0.0
    if ball + disk < 0.025 * scale:
        return
    half[half < scale * 0.001] = 0
    extent = half + ball + disk * (np.arange(3) != axis)
    if np.any(extent < 0.32 * mesh.extents) or np.any(extent > 0.64 * mesh.extents):
        return
    if ground:
        if abs(center[2] - extent[2]) > 0.03 * scale:
            return
        center[2] = extent[2]
    fitted = rounded_body(half, ball, disk, axis, center)
    return fitted, dict(
        method="rounded_body",
        axis="xyz"[axis],
        sphere_mm=ball,
        disk_mm=disk,
        support_error_mm=float(cost),
    )
