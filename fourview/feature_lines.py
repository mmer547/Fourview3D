"""Visibility-tested feature correspondences inside the foreground."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .native import rasterize
from .refine import coefficients


@dataclass
class Lines:
    vertices: np.ndarray
    alpha: np.ndarray
    source: np.ndarray
    normal: np.ndarray
    residual: np.ndarray
    weights: np.ndarray
    gradient: np.ndarray
    view: int

    def points(self, vertices):
        a, b = self.vertices.T
        return vertices[a] * (1 - self.alpha[:, None]) + vertices[b] * self.alpha[:, None]


def sample_edges(mesh, camera, shape, spacing):
    """Sample sharp edges and apparent contours on the visible side of a fold."""
    uv, z = camera.apply(mesh.vertices)
    uv += (np.array(shape[::-1]) - 1) / 2
    depth, face = rasterize(mesh, uv, shape, z)
    fg = face >= 0
    inside = cv.distanceTransform(fg.astype("uint8"), cv.DIST_L2, 3)
    adj = mesh.face_adjacency
    ends = mesh.face_adjacency_edges
    normals = mesh.face_normals
    dot = np.einsum("ij,ij->i", normals[adj[:, 0]], normals[adj[:, 1]])
    front = (normals @ camera.R[2]) - np.einsum(
        "ij,ij->i", normals, mesh.triangles_center + np.r_[camera.offset, 0] @ camera.R / camera.m
    ) * camera.m / camera.f
    a, b = front[adj].T
    occludes = (a > 0) != (b > 0)
    length = np.linalg.norm(uv[ends[:, 0]] - uv[ends[:, 1]], axis=1)
    select = ((dot < 0.97) | occludes) & (np.maximum(a, b) > 0) & (length > 0.27)
    idx = np.flatnonzero(select)
    if not len(idx):
        return
    lengths = length[idx]
    counts = np.clip(np.ceil(lengths / spacing), 1, 256).astype(int)
    ids = np.repeat(np.arange(len(idx)), counts)
    alpha = (np.arange(len(ids)) - (np.cumsum(counts) - counts)[ids] + 0.5) / counts[ids]
    pick = idx[ids]
    pairs = ends[pick]
    pts = (
        mesh.vertices[pairs[:, 0]] * (1 - alpha[:, None])
        + mesh.vertices[pairs[:, 1]] * alpha[:, None]
    )
    p, zz = camera.apply(pts)
    p += (np.array(shape[::-1]) - 1) / 2
    x, y = np.rint(p).astype(int).T
    h, w = shape
    x = x.clip(0, w - 1)
    y = y.clip(0, h - 1)
    # Require a supporting face in the z-buffer, including very thin triangles.
    seen = np.zeros(len(pts), bool)
    boundary = adj[pick]
    for j, k in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        f = face[(y + j).clip(0, h - 1), (x + k).clip(0, w - 1)]
        seen |= (f == boundary[:, 0]) | (f == boundary[:, 1])
    good = seen & (inside[y, x] > max(2, spacing * 1.1)) & (zz >= depth[y, x] - spacing * 2)
    if not good.any():
        return
    # Bound memory on highly tessellated silhouettes without reweighting long edges.
    g = np.flatnonzero(good)
    if len(g) > 6000:
        g = g[np.linspace(0, len(g) - 1, 6000, dtype=int)]
    tangent = (uv[pairs[g, 1]] - uv[pairs[g, 0]]) / length[pick[g], None]
    confidence = np.where(occludes[pick[g]], 1.0, np.clip((1 - dot[pick[g]]) * 3, 0.18, 1))
    return pairs[g], alpha[g], p[g], tangent, confidence * length[pick[g]] / counts[ids[g]], pts[g]


def observe(mesh, camera, view, index):
    """Search along projected normals for locally coherent, oriented image lines."""
    rgb, mask = view
    span = max(cv.boundingRect(mask)[2:])
    pitch = max(1.1, span / 450)
    samples = sample_edges(mesh, camera, mask.shape, pitch)
    if samples is None:
        return
    pairs, alpha, p, tangent, weight, xyz = samples
    n = tangent[:, ::-1] * [-1, 1]
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype("f")
    # Preserve edges even on dark surfaces without amplifying sensor noise excessively.
    tone = gray * 0.55 + 27 * np.log1p(gray / 5)
    image = cv.GaussianBlur(tone, (0, 0), max(0.8, span * 0.0012))
    gradient = np.stack(
        [cv.Sobel(image, cv.CV_32F, i, 1 - i, ksize=3, scale=0.125) for i in [1, 0]], axis=2
    )
    margin = cv.distanceTransform(mask.astype("uint8"), cv.DIST_L2, 3)
    gradient[margin < max(2, pitch * 1.7)] = 0
    radius = int(np.clip(span * 0.022, 4, 24))
    offsets = np.arange(-radius, radius + 1)
    rays = p[:, None, :] + n[:, None, :] * offsets[None, :, None]
    strength = []
    for delta in (-2, -1, 0, 1, 2):
        grid = (rays + delta * pitch * tangent[:, None, :]).astype("f")
        d = cv.remap(gradient, grid, None, cv.INTER_LINEAR)
        aligned = (d * n[:, None, :]).sum(2)
        strength.append(aligned * np.abs(aligned) / (1 + np.linalg.norm(d, axis=2)))
    strength = np.array(strength)
    coherence = np.abs(strength.mean(0))
    quality = coherence / (np.abs(strength).mean(0) + 1)
    score = coherence * quality / (coherence + 7) * np.exp(-0.95 * (offsets / radius) ** 2)
    peak = score.argmax(1)
    rows = np.arange(len(p))
    confidence = score[rows, peak]
    good = (confidence > 0.19) & (peak > 0) & (peak < len(offsets) - 1)
    if not good.any():
        return
    i = rows[good]
    j = peak[i]
    a, b, c = score[i, j - 1], score[i, j], score[i, j + 1]
    correction = 0.5 * (c - a) / np.maximum(1e-8, 2 * b - a - c)
    shifts = offsets[j] + correction.clip(-0.5, 0.5)
    q = (xyz[i] @ camera.R.T) * camera.m
    _, jac = coefficients(camera, q, p[i] - (np.array(mask.shape[::-1]) - 1) / 2, n[i])
    return Lines(pairs[i], alpha[i], p[i], n[i], shifts, weight[i] * confidence[i] ** 2, jac, index)


def paired_rim(poly, gray):
    """Adjust the width between opposed straight image lines without moving the centre."""
    if len(poly) != 4:
        return poly
    poly = np.asarray(poly, dtype=float)
    sides = np.roll(poly, -1, axis=0) - poly
    spans = np.linalg.norm(sides, axis=1)
    if min(spans) < 10:
        return poly
    midpoint = poly.mean(axis=0)
    radius = min(5.0, 0.10 * min(spans))
    offsets = np.linspace(-radius, radius, 41)
    values = []
    for first, last in zip(poly, np.roll(poly, -1, axis=0), strict=True):
        samples = np.linspace(first, last, 39)[6:-6]
        normal = samples.mean(0) - midpoint
        if np.linalg.norm(normal) < 1.0e-5:
            return poly
        normal /= np.linalg.norm(normal)
        uv = (samples[:, None, :] + offsets[None, :, None] * normal).astype("f")
        if (uv < 0).any() or (uv >= np.array(gray.shape[::-1]) - 1).any():
            values.append(None)
            continue
        strip = cv.remap(gray.astype("f", copy=False), uv, None, cv.INTER_LINEAR)
        med = np.median(strip, axis=0)
        grad = np.gradient(cv.GaussianBlur(med[None], (0, 1), 0.5 * 20 / radius)[0])
        peak = np.argmax(grad / (1 + (0.6 * offsets / radius) ** 2))
        if peak < 2 or peak > 38 or np.ptp(med) < 1.5 or grad[peak] * 20 / radius < 0.9:
            values.append(None)
        else:
            values.append(offsets[peak])
    adjusted = poly.copy()
    for j in range(2):
        a, b = values[j], values[j + 2]
        if a is None or b is None or abs(a - b) > 0.65 * radius:
            continue
        u = sides[(j + 1) % 4] / spans[(j + 1) % 4]
        adjusted += np.sign((poly - midpoint) @ u)[:, None] * u * (a + b) * 0.5
    return adjusted


def adjusted_rims(rims, views):
    """Only update paired straight boundaries of known rectangular apertures."""
    from dataclasses import replace

    gray = {}
    result = []
    for rim in rims:
        if not rim.rectangular:
            result.append(rim)
            continue
        if rim.image not in gray:
            gray[rim.image] = cv.cvtColor(views[rim.image][0], cv.COLOR_RGB2GRAY)
        p = paired_rim(rim.polygon, gray[rim.image])
        result.append(replace(rim, polygon=p))
    return result


def adjust_parts(frame, photos, rims, refined, parts):
    # Preserve the original supporting planes and the registration of the
    # outer edges. Only the paired interior widths change before the cut.
    by_rim = {id(old): new for old, new in zip(rims, refined, strict=True)}
    spans = []
    for rim, lo, hi, end, width, w, h, u in parts[-1]:
        new = by_rim[id(rim)]
        q = new.lift(photos[new.image].camera, frame.origin[new.axis])
        a, _, b = np.ptp(frame.local(q), axis=0)
        if a < 0.96 * width and b < 0.96 * (hi - lo):
            spans.append((new, lo, hi, end, width, a, b, u))
        else:
            spans.append((rim, lo, hi, end, width, w, h, u))
    return (*parts[:-1], spans)


def overlay(lines, mesh, camera, view):
    """Show the image targets and fitted mesh on the foreground only."""
    rgb, mask = view
    result = np.where(mask[:, :, None] > 0, rgb, np.uint8(230))
    fitted = camera.apply(lines.points(mesh.vertices))[0] + (np.array(mask.shape[::-1]) - 1) * 0.5
    target = lines.source + lines.normal * lines.residual[:, None]
    width = max(1, max(mask.shape) // 600)
    # Draw at most one high-confidence correspondence per cell.
    order = np.argsort(-lines.weights)
    _, selected = np.unique(np.floor(target[order] / (7 * width)), axis=0, return_index=True)
    indices = order[selected]
    for a, b in zip(
        np.rint(fitted[indices]).astype(int), np.rint(target[indices]).astype(int), strict=True
    ):
        cv.line(result, a, b, (251, 250, 242), width, cv.LINE_AA)
        cv.circle(result, b, 2 * width, (16, 209, 229), -1, cv.LINE_AA)
        cv.circle(result, a, width, (255, 143, 33), -1, cv.LINE_AA)
    return cv.imencode(".jpg", result[:, :, ::-1])[1].tobytes()
