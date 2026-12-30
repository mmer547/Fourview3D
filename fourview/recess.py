"""Use paired rim and floor lines to test rectangular recess hypotheses."""

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr


def depth_from_edges(camera, image, center, half, basis, limit):
    """Joint fit of opposite walls, sharing a single floor depth.

    basis[0:2] are tangent axes. basis[2] points out of the supporting plane.
    A wall whose camera lies inside its half-space projects onto a dark strip.
    Its apparent width on the rim plane follows from similar triangles.
    """
    if not np.isfinite(camera.f):
        return
    eye = (np.r_[-camera.offset, camera.f] @ camera.R / camera.m - center) @ basis.T
    scale = min(half)
    if eye[2] <= 0 or np.linalg.norm(eye[:2]) > 0.55 * eye[2] or limit < 0.16 * scale:
        return
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    samples = []
    offsets = np.linspace(-0.22, 0.48, 80) * scale
    for axis in (0, 1):
        for side in (-1, 1):
            normal = basis[axis] * side
            anchor = center + normal * half[axis]
            row = anchor + np.linspace(-0.45, 0.45, 41)[:, None] * half[1 - axis] * basis[1 - axis]
            pts = row[:, None, :] - offsets[None, :, None] * normal
            uv = camera.apply(pts.reshape(-1, 3))[0] + (np.array(gray.shape[::-1]) - 1) / 2
            if (uv < 0).any() or (uv >= np.array(gray.shape[::-1]) - 1).any():
                continue
            band = cv.remap(gray, uv.reshape(41, -1, 2).astype("f"), None, cv.INTER_LINEAR)
            # The floor must be darker than the surface, and a distinct
            # shadow must separate the two along most of the measured line.
            prof = np.median(band, axis=0)
            outer, inner = np.median(prof[:7]), np.median(prof[-10:])
            baseline = half[axis] - side * eye[axis]
            if outer < inner + 22 or inner < prof.min() + 10 or baseline < 0.04 * eye[2]:
                continue
            if np.mean(band.min(1) < inner - 8) < 0.65:
                continue
            samples.append((baseline, prof, outer, inner))
    if len(samples) < 2:
        return
    baseline, profile, outer, inner = [np.asarray(col) for col in zip(*samples, strict=True)]
    n = len(samples)
    # Allow small localization error, unknown wall intensity, and optical blur.
    px = eye[2] / camera.f

    def residual(params):
        depth, blur = params[:2]
        shift, wall = np.split(params[2:], 2)
        width = (baseline - shift) * depth / (eye[2] + depth)
        t = offsets[None, :] - shift[:, None]
        left = ndtr(-t / blur)
        right = ndtr((t - width[:, None]) / blur)
        pred = outer[:, None] * left + inner[:, None] * right + wall[:, None] * (1 - left - right)
        return (pred - profile).ravel()

    start = np.r_[0.6 * limit, 0.8 * px, np.zeros(n), profile.min(axis=1) * 0.8]
    bounds = (
        np.r_[0, 0.35 * px, np.full(n, -0.14 * scale), np.zeros(n)],
        np.r_[limit, 1.7 * px, np.full(n, 0.14 * scale), inner],
    )
    result = least_squares(residual, start, bounds=bounds, loss="soft_l1", f_scale=4, max_nfev=75)
    rms = np.sqrt(np.mean(result.fun**2))
    d = result.x[0]
    if not result.success or rms > 7 or d < 0.1 * scale or d >= 0.99 * limit:
        return
    return dict(depth_mm=float(d), wall_count=n, fit_rms=float(rms))


def cut(mesh, center, half, basis, depth):
    """Cut only a bounded recess in an existing supporting surface."""
    import trimesh
    from manifold3d import Manifold, Mesh

    solid = Manifold(Mesh(mesh.vertices.astype("f"), mesh.faces.astype("uint32")))
    padding = 0.15 * min(half)
    box = Manifold.cube([2 * half[0], 2 * half[1], depth + padding])
    corner = center - np.r_[half, depth] @ basis
    obj = solid - box.transform(np.column_stack([basis.T, corner]))
    if obj.is_empty():
        return
    raw = obj.to_mesh()
    result = trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts)
    fraction = (mesh.volume - result.volume) / (4 * np.prod(half) * depth)
    if 0.7 < fraction < 1.18 and np.allclose(result.bounds, mesh.bounds, atol=0.001):
        return result
