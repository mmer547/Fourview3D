"""Shared pinhole geometry and differentiable silhouette constraints.

Image y runs down. Camera z increases towards the camera. Focal lengths
are in pixels and `k` is the long side divided by focal length.
"""

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares

from .native import lib

angles = (
    [(-90, 0), (90, 0), (0, 0), (0, 90)]
    + [(x, 32) for x in [-45, 45, 135, 225]]
    + [(45 * i, [28, 62, 15, 60, 8, 60, 15, 62][i]) for i in range(8)]
    + [(11.25 + 22.5 * i, [56, 12, 43, 70][i % 4]) for i in range(16)]
)


def camera(yaw, pitch):
    y, p = np.deg2rad([yaw, pitch])
    u = np.array([np.cos(y), np.sin(y), 0])
    v = np.array([np.sin(y) * np.sin(p), -np.cos(y) * np.sin(p), -np.cos(p)])
    return np.array([u, v, np.cross(v, u)])


A = np.array([camera(*q) for q in angles])


def rot(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def roll_angle(image, index):
    rgb, mask = image
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    gray = np.where(mask, gray, 195).astype("uint8")
    lines = cv.createLineSegmentDetector(0).detect(gray)[0]
    rect = cv.minAreaRect(cv.findNonZero(mask))[2]
    edge = (rect + 45) % 90 - 45
    if lines is None:
        return edge if abs(edge) < 15 else 0.0
    d = lines.reshape(-1, 2, 2)
    dx, dy = (d[:, 1] - d[:, 0]).T
    angle = (np.degrees(np.arctan2(dy, dx)) + 45) % 90 - 45
    length = np.hypot(dx, dy)
    grid = np.linspace(-15, 15, 301)
    votes = np.exp(-0.5 * ((grid[:, None] - angle[None]) / 1.1) ** 2).dot(length**1.7)
    best = grid[votes.argmax()]
    if index in [1, 2] and abs(edge) < 15 and abs(best - edge) > 3:
        best = edge
    return 0.0 if abs(best) < 0.32 else float(best)


def mask_points(mask):
    contour = max(cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0], key=cv.contourArea)
    return cv.convexHull(contour).reshape(-1, 2).astype(float)


def frame(image, angle):
    pts = mask_points(image[1]) @ rot(np.radians(angle))
    return ((pts.max(0) + pts.min(0)) / 2) @ rot(-np.radians(angle)), np.ptp(pts, axis=0) + 1


def rotation(base, rad, *, phase_shift=True):
    """Return world-to-camera rotation and its three derivatives, in radians."""
    x, y, z = rad
    sx, cx, sy, cy = np.sin(x), np.cos(x), np.sin(y), np.cos(y)
    rx = np.array([[1.0, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1.0, 0], [-sy, 0, cy]])
    rz = np.eye(3)
    rz[:2, :2] = rot(z)
    r = rz @ ry @ rx @ base
    dx = np.array([[0.0, 0, 0], [0, -sx, -cx], [0, cx, -sx]])
    dy = np.array([[-sy, 0, cy], [0, 0, 0], [-cy, 0, -sy]])
    # Equivalent derivatives have different roundoff. Retain both evaluation
    # orders for deterministic replay of the two legacy camera parameterizations.
    dz = np.zeros((3, 3))
    dz[:2, :2] = (
        rot(z + np.pi / 2) if phase_shift else np.array([[-rz[1, 0], -rz[0, 0]], [rz[0, 0], -rz[1, 0]]])
    )
    return r, [rz @ ry @ dx @ base, rz @ dy @ rx @ base, dz @ ry @ rx @ base]


def pinhole(points, R, m, offset, principal, inv_f):
    q = points @ R.T
    den = 1.0 - q[..., 2:] * m * inv_f
    return principal + (m * q[..., :2] + offset) / den


def project_view(points, view, pose, k, *, depth=False):
    """Project a posed point set. Optionally return perspective-correct depth."""
    R, _ = rotation(view.base, pose[:3])
    q = (points @ R.T) * np.exp(pose[3])
    den = 1.0 - q[..., 2:3] * k / view.dim
    if depth:
        inv = 1.0 / den
        return (q[..., :2] + pose[4:6]) * inv + view.c, q[..., 2] * inv[..., 0], R
    return view.c + (q[..., :2] + pose[4:6]) / np.maximum(0.15, den)


def projection_terms(points, base, pose, k, dim, *, scale_first=True, phase_shift=True):
    R, dR = rotation(base, pose[:3], phase_shift=phase_shift)
    m = np.exp(pose[3])
    # Preserve the floating point order of the two basis representations.
    q = points @ (m * R).T if scale_first else (points @ R.T) * m
    den = 1.0 - q[:, 2:3] * (k / dim)
    uv = (q[:, :2] + pose[4:6]) / den
    return R, dR, m, q, den, uv


def projection_jacobian(points, basis, base, pose, principal, k, dim, *, shared=None, scale_first=True):
    """Columns are primary shape, reciprocal focal, 6 camera and optional warp."""
    R, dR, m, q, den, uv = projection_terms(points, base, pose, k, dim, scale_first=scale_first)
    size = basis.shape[-1]
    n = size if shared is None else shared
    dq = np.empty((len(q), 3, size + 4))
    dq[:, :, :size] = (m * R) @ basis
    for j, M in enumerate(dR):
        dq[:, :, size + j] = points @ (m * M).T if scale_first else (points @ M.T) * m
    dq[:, :, size + 3] = q
    d = (dq[:, :2, :] + (uv * (k / dim))[:, :, None] * dq[:, 2:, :]) / den[:, :, None]
    jac = np.zeros((len(q), 2, size + 7))
    jac[:, :, :n] = d[:, :, :n]
    jac[:, :, n] = uv * q[:, 2:] / (den * dim)
    jac[:, :, n + 1 : n + 5] = d[:, :, size:]
    jac[:, :, n + 7 :] = d[:, :, n:size]
    jac[:, 0, n + 5] = jac[:, 1, n + 6] = 1 / den[:, 0]
    return uv + principal, jac


def active(uv, parts, target):
    """Return signed distance, normal and edge parameter, plus vertex ids.

    A convex part takes the maximum of its line distances. The union takes
    the minimum over parts. Stream large indexed models through the native
    kernel to avoid the dense point-by-edge matrix.
    """
    pts = uv.astype("f")
    edges, stops = [], []
    end = 0
    for part in parts:
        group = np.arange(*part) if isinstance(part, tuple) else part
        ix = group[cv.convexHull(pts[group], returnPoints=False).ravel()]
        if len(ix) < 3:
            continue
        edges.append(np.column_stack([ix, np.roll(ix, -1)]))
        end += len(ix)
        stops.append(end)
    if not edges:
        raise ValueError("投影輪郭が小さすぎます。")
    edges = np.ascontiguousarray(np.vstack(edges), np.int32)
    if len(uv) > 3000:
        uv = np.ascontiguousarray(uv, float)
        target = np.ascontiguousarray(target, float)
        stops = np.asarray(stops, np.int32)
        ans = np.empty((len(target), 4))
        ids = np.empty((len(target), 2), np.int32)
        lib.contours(
            uv.ctypes.data,
            edges.ctypes.data,
            stops.ctypes.data,
            len(stops),
            target.ctypes.data,
            len(target),
            ans.ctypes.data,
            ids.ctypes.data,
        )
        return ans, ids
    i, j = edges.T
    v = uv[j] - uv[i]
    vv = np.maximum((v * v).sum(axis=1), 1e-12)
    normal = np.column_stack((v[:, 1], -v[:, 0])) / np.sqrt(vv[:, None])
    D = target @ normal.T - (uv[i] * normal).sum(axis=1)
    idx = np.arange(len(target))
    best = np.full(len(idx), np.inf)
    ids = np.zeros(len(idx), int)
    start = 0
    for stop in stops:
        hit = start + D[:, start:stop].argmax(1)
        d = D[idx, hit]
        ids[d < best] = hit[d < best]
        best = np.minimum(best, d)
        start = stop
    lo = i[ids]
    t = ((target - uv[lo]) * v[ids]).sum(1) / vv[ids]
    return np.column_stack([best, -normal[ids], t]), edges[ids]


def contour_error(xy, jac, measured, parts):
    ans, ids = active(xy, parts, measured)
    normal = ans[:, 1:3]
    da = np.einsum("ij,ijk->ik", normal, jac[ids[:, 0]])
    db = np.einsum("ij,ijk->ik", normal, jac[ids[:, 1]])
    return ans[:, 0], da + (db - da) * ans[:, 3:4]


def view_jacobian(local, variables, shared, start, span=6):
    """Scatter a view's derivatives into a joint multi-view system."""
    mat = np.zeros((len(local), variables))
    mat[:, :shared] = local[:, :shared]
    mat[:, start : start + span] = local[:, shared : shared + span]
    tail = local.shape[1] - shared - span
    if tail:
        mat[:, -tail:] = local[:, -tail:]
    return mat


def optimize(evaluate, start, bounds, steps, *, scale=1.0, ftol=1e-8, xtol=1e-8):
    # Robust losses in scipy can modify residuals and their Jacobian in-place.
    return least_squares(
        lambda x: evaluate(x)[0].copy(),
        start,
        jac=lambda x: evaluate(x)[1].copy(),
        bounds=bounds,
        x_scale="jac",
        loss="soft_l1",
        f_scale=scale,
        ftol=ftol,
        xtol=xtol,
        max_nfev=steps,
    )


def intersect_plane(uv, view, pose, k, z):
    """Intersect a bundle of pinhole rays with the world plane Z=z."""
    rotmat, _ = rotation(view.base, pose[:3])
    u = np.asarray(uv) - view.c
    points = np.column_stack([(u - pose[4:6]) * np.exp(-pose[3]), np.zeros(len(u))]) @ rotmat
    direction = np.column_stack([-u * (k / view.dim), np.ones(len(u))]) @ rotmat
    if np.any(abs(direction[:, 2]) < 1e-6):
        raise ValueError("面が撮影方向と平行です。")
    return points + direction * ((z - points[:, 2]) / direction[:, 2])[:, None]
