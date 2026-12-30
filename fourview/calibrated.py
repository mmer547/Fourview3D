"""Silhouette fitting in millimetres, with one placement shared by calibrated views."""

from dataclasses import replace

import numpy as np

from .capture import ViewGeometry
from .geometry import contour_error, optimize, rot
from .markers import principal
from .metric import distance, seed_cloud, validate_angles


def seed_volume(cameras, views):
    """Coarse visual hull used only for initialization, with the board as z=0."""
    validate_angles(cameras)
    if len(cameras) != len(views):
        raise ValueError("カメラの数と画像の数が一致しません。")
    xyz = seed_cloud(cameras, [distance(mask) for _, mask in views], margin=0.65)
    return xyz


def placement(pose):
    """Natural scale, in-plane rotation and translation on the printed plane."""
    scale, yaw, x, y = pose
    R = np.eye(3)
    R[:2, :2] = rot(yaw)
    return scale, R, np.array([x, y, 0.0])


def place(points, basis, pose):
    scale, R, t = placement(pose)
    p = points @ R.T
    jac = np.zeros((*points.shape, basis.shape[2] + 4))
    jac[:, :, :-4] = (scale * R) @ basis
    jac[:, :, -4] = p
    jac[:, 0, -3] = -scale * p[:, 1]
    jac[:, 1, -3] = scale * p[:, 0]
    jac[:, 0, -2] = 1
    jac[:, 1, -1] = 1
    return scale * p + t, jac


def project(camera, points, basis):
    """Pinhole projection and its analytic derivatives; intrinsics stay fixed."""
    q = points @ camera.R.T + camera.t
    z = q[:, 2:]
    if np.any(z <= 1):
        raise ValueError("被写体とレンズの距離が足りません。")
    uv = q[:, :2] / z
    dq = camera.R @ basis
    jac = (dq[:, :2] - uv[:, :, None] * dq[:, 2:]) * (camera.f / z)[:, :, None]
    return principal(camera.shape) + camera.f * uv, jac


def observations(cameras, views):
    out = []
    for c, view in zip(cameras, views, strict=True):
        obs = ViewGeometry(view, c.R)
        target = obs.sample(min(360, len(obs.outline) - 1))
        # Combine the silhouette pixel floor and measured registration uncertainty.
        sigma = np.hypot(0.12, np.hypot(0.65, c.error) * c.t[2] / c.f)
        weight = c.t[2] / c.f / sigma
        outside = -distance(view[1])
        outside -= 0.5 * np.sign(outside)
        out.append((c, target, weight, outside))
    return out


def overflow(uv, derivative, field, slack):
    """Penalize protrusions missed by fitting only the observed contour to the model."""
    h, w = field.shape
    x, y = uv.T
    u = np.clip(x.astype(int), 0, w - 2)
    v = np.clip(y.astype(int), 0, h - 2)
    a, b = np.clip(x - u, 0.0, 1.0), np.clip(y - v, 0.0, 1.0)
    f00, f10 = field[v, u], field[v, u + 1]
    f01, f11 = field[v + 1, u], field[v + 1, u + 1]
    low = f00 + a * (f10 - f00)
    high = f01 + a * (f11 - f01)
    residual = low + b * (high - low) - slack
    grad = np.column_stack([(1 - b) * (f10 - f00) + b * (f11 - f01), high - low])
    # Continue the distance beyond the frame instead of wrapping array indices.
    offset = uv - np.column_stack([u + a, v + b])
    residual += np.abs(offset).sum(1)
    grad = np.where(offset != 0, np.sign(offset), grad)
    grad[residual <= 0] = 0
    return np.maximum(residual, 0), np.einsum("ij,ijk->ik", grad, derivative)


def offset_bound(camera):
    """At most 4.5% of range or 7 mm in either image-plane direction."""
    return min(7.0, 0.045 * camera.t[2])


def shifted(camera, offset):
    """Object-to-board registration in the camera tangent plane, in millimetres."""
    delta = np.asarray(offset)
    if delta.shape == (2,):
        delta = np.r_[delta, 0.0]
    return replace(camera, t=camera.t + delta)


def fit(samples, shape, prior, confidence, bounds, constraints, *, start=None, register=False):
    """Optimize shape and placement; shape() returns points, derivatives and convex parts."""
    n = len(prior)
    if register:
        # Permit a small object/board misalignment, but keep focal length, roll,
        # range and the board calibration itself fixed. Penalize unsupported drift.
        zeros = np.zeros(2 * len(samples))
        limits = np.repeat([offset_bound(c) for c, *_ in samples], 2)
        prior = np.r_[prior, zeros]
        sigma = np.repeat([np.clip(2 * c.error * c.t[2] / c.f, 0.2, 1.5) for c, *_ in samples], 2)
        confidence = np.r_[confidence, 1 / sigma]
        bounds = (np.r_[bounds[0], -limits], np.r_[bounds[1], limits])
        if start is not None:
            start = np.r_[start, zeros]
    cached = None

    def evaluate(x):
        nonlocal cached
        if cached is not None and np.array_equal(x, cached[0]):
            return cached[1:]
        points, basis, parts = shape(x[: n - 4])
        world, jac = place(points, basis, x[n - 4 : n])
        residual = [confidence * (x - prior)]
        rows = [np.diag(confidence)]
        # Soft constraints on the shape parameters are small and model-dependent.
        c = constraints(x[: n - 4])
        penalty = np.zeros((len(c), len(x)))
        for i in range(n - 4):
            other = x[: n - 4].copy()
            other[i] += 1e-6
            penalty[:, i] = (constraints(other) - c) * 1e6
        residual.append(c * 30)
        rows.append(penalty * 30)
        for j, (camera, target, weight, outside) in enumerate(samples):
            if register:
                i = n + 2 * j
                camera = shifted(camera, x[i : i + 2])
            uv, derivative = project(camera, world, jac)
            if register:
                dz = world @ camera.R[2] + camera.t[2]
                extended = np.zeros((len(uv), 2, len(x)))
                extended[:, :, :n] = derivative
                extended[:, 0, i] = extended[:, 1, i + 1] = camera.f / dz
                derivative = extended
            e, g = contour_error(uv, derivative, target, parts)
            residual.append(e * weight)
            rows.append(g * weight)
            e, g = overflow(uv, derivative, outside, 1.2 / weight)
            residual.append(e * weight)
            rows.append(g * weight)
        cached = (x.copy(), np.concatenate(residual), np.vstack(rows))
        return cached[1:]

    initial = np.clip(prior if start is None else start, bounds[0] + 1.0e-6, bounds[1] - 1.0e-6)
    result = optimize(evaluate, initial, bounds, 45, scale=1.6, ftol=1.0e-5, xtol=1.0e-6)
    result.offsets = result.x[n:].reshape(-1, 2)
    result.x = result.x[:n]
    return result


def consensus(cameras, offsets):
    """Recover the shared board origin after per-view tangent registration.

    Backproject offsets onto the board. The geometric median limits the pull
    of a displaced sheet or poorly localized tag. Ignore grazing views where
    inverting the plane would amplify small errors without bound.
    """
    estimates = []
    for c, d in zip(cameras, offsets, strict=True):
        if abs(c.R[2, 2]) >= 0.2:
            estimates.append(np.linalg.solve(c.R[:2, :2], d))
    if len(estimates) < 3:
        return np.zeros(2)
    points = np.stack(estimates)
    center = np.median(points, axis=0)
    for _ in range(100):
        weights = 1 / np.maximum(1e-4, np.linalg.norm(points - center, axis=1))
        update = np.average(points, axis=0, weights=weights)
        if np.linalg.norm(update - center) < 1e-5:
            break
        center = update
    return center
