"""Differentiable pinhole silhouette fitting for a generic two-axle vehicle.
The reconstruction path requires only photographs and a scale, no reference files.
"""

import cv2 as cv
import numpy as np
import trimesh

from ..capture import IDS, SHOTS, ViewGeometry, required
from ..geometry import (
    A,
    frame,
    optimize,
    projection_jacobian,
    roll_angle,
    rot,
    rotation,
    view_jacobian,
)
from ..geometry import contour_error as distance_jacobian
from ..geometry import pinhole as project
from ..mesh import fit_size, isosurface, printable
from ..outline import rounded_support
from ..result import Result

# Internal length units, converted once at export. Dimensions are shared across views.
L = 70.0
N = 19
LEVELS = np.array([0.0, 0.65, 1.0])
LABELS = "half_width height clearance belt round tire front_axle rear_axle poke tire_width windshield_base windshield_mid roof_start hatch_base hatch_mid roof_end cabin_width_bottom cabin_width_mid cabin_width_top".split()
LOW = np.array([10, 14, 1, 8, 0.3, 3, -28, 13, -1.3, 3, -32, -29, -25, 0, -1, -2, 7, 7, 6])
HIGH = np.array([20, 36, 7, 23, 5, 9, -13, 28, 1.8, 9, 0, 6, 11, 34, 33, 33, 19, 19, 18])
SIGMA = np.array([2.5, 3.5, 1, 3, 1.7, 1, 2, 2, 0.45, 1.3, 5, 4, 4, 5, 4, 4, 2, 2, 2])


def arch_gap(radius):
    """Nominal radial clearance at the internal 70 mm reference length."""
    return max(0.55, 0.10 * radius)


def components(s, flex=False):
    w, h, f, b, c, r, ax, bx, offset, thick = s[:10]
    # Round the chassis using support points on eight corner spheres.
    v = np.linspace(-np.pi / 2, np.pi / 2, 9)
    signs, delta = rounded_support(6)
    body = signs * [L / 2, w, (b - f) / 2] + delta * c + [0, 0, (b + f - h) / 2]
    if flex:
        # Extra samples along the straight portions of the chassis, before bending.
        sides = []
        for t in np.linspace(-0.9, 0.9, 11):
            for sign in [-1, 1]:
                for a in v:
                    sides.append(
                        [
                            (L / 2 - c) * t,
                            sign * (w - c + c * np.cos(a)),
                            (b if a >= 0 else f) - h / 2 + c * (np.sin(a) - (1 if a >= 0 else -1)),
                        ]
                    )
        body = np.vstack([body, sides])
    # Cabin sections, then four finite cylinders.
    cab = []
    for j, l in enumerate(LEVELS):
        for x in (s[10 + j], s[13 + j]):
            for sign in [-1, 1]:
                cab.append([x, sign * s[16 + j], b + (h - b) * l - h / 2])
    return [body, np.array(cab), *wheels(w, r, ax, bx, offset, thick, h / 2)]


def wheels(w, r, ax, bx, offset, thick, center=0):
    parts = []
    t = np.arange(48) * np.pi / 24
    for x in (ax, bx):
        for sign in (-1, 1):
            parts.append(
                np.column_stack(
                    [
                        np.tile(x + r * np.cos(t), 2),
                        np.repeat(sign * np.array([w + offset, w + offset - thick]), len(t)),
                        np.tile(r * (1 + np.sin(t)) - center, 2),
                    ]
                )
            )
    return parts


def basis(flex=False):
    zero = components(np.zeros(N), flex)
    start = np.cumsum([0] + [len(x) for x in zero])
    base = np.vstack(zero)
    return (
        base,
        np.stack([np.vstack(components(e, flex)) - base for e in np.eye(N)], axis=2),
        list(zip(start, start[1:], strict=False)),
    )


BASE, BASIS, PARTS = basis()
FBASE, FBASIS, FPARTS = basis(True)


def warp_points(points, s, coef, with_jac=False):
    # Independent longitudinal curvature in plan and elevation, about the ground.
    out = points.copy()
    u = points[:, 0] / (L / 2)
    f = np.column_stack([np.minimum(u, 0) ** 2, np.maximum(u, 0) ** 2])
    df = np.column_stack([np.minimum(u, 0), np.maximum(u, 0)]) * (4 / L)
    if with_jac:
        basis = np.zeros((len(points), 3, N + len(coef)))
        basis[:, :, :N] = FBASIS
    for axis, start in [(1, 0), (2, 2)]:
        a = coef[start : start + 2]
        mult = f @ a
        slope = df @ a
        if len(coef) == 8:
            # A second longitudinal basis bends the shoulder while preserving
            # the centre and both end sections. Share it between pinhole and solid.
            mid = coef[4 + start : 6 + start]
            g = f * (1.0 - f)
            mult += g @ mid
            slope += (df * (1.0 - 2 * f)) @ mid
        coord = points[:, axis] + (0.5 * s[1] if axis == 2 else 0)
        out[:, axis] += mult * coord
        if with_jac:
            basis[:, axis, :N] *= (1 + mult)[:, None]
            if axis == 2:
                basis[:, axis, 1] += 0.5 * mult
            basis[:, axis, :N] += (coord * slope)[:, None] * FBASIS[:, 0]
            basis[:, axis, N + start : N + start + 2] = coord[:, None] * f
            if len(coef) == 8:
                basis[:, axis, N + start + 4 : N + start + 6] = coord[:, None] * g
    if with_jac:
        return out, basis
    return out


def vertices(s):
    return BASE + BASIS @ s[:N]


def render(points, base, params, principal, k, basis=BASIS):
    return projection_jacobian(
        points, basis, base, params, principal, k, max(principal * 2 + 1), shared=N, scale_first=False
    )


def contour_error(xy, jac, measured, parts=PARTS):
    return distance_jacobian(xy, jac, measured, parts)


def sections(image, angle):
    center, (width, height) = frame(image, angle)
    # Estimate the cabin profile from the upper side silhouette.
    coords = (cv.findNonZero(image[1]).reshape(-1, 2) - center) @ rot(np.radians(angle)) * L / width
    H = height * L / width
    x, z = coords.T
    z = H / 2 - z
    hood = np.percentile(z[(x < -25) & (x > -32)], 98)
    hood = np.clip(hood, 0.44 * H, 0.76 * H)
    edge = []
    for t in [0.12, 0.63, 0.95]:
        pts = x[z > hood + t * (H - hood)]
        edge.append([pts.min(), pts.max()] if len(pts) else [-7, 11])
    return H, hood, np.array(edge).T.ravel()


def init(images, parallel):
    angles = [roll_angle(im, i) for i, im in enumerate(images[:3])]
    height, belt, roof = sections(images[1], angles[1])
    a, b = frame(images[2], angles[2])[1]
    w = 0.5 * L * b / a
    s = np.r_[w, height, 3.5, belt, 2.3, 5.8, -22, 22, 0.1, 5.5, roof, w - 1.4, w - 2.5, w - 3.6]
    return np.r_[np.clip(s, LOW + 0.01, HIGH - 0.01), 0.0 if parallel else 0.44], angles


def camera_start(obs, s, angle):
    a = np.radians(angle)
    pos, size = frame(obs.image, angle)
    q = vertices(s) @ obs.base.T
    m = np.mean(size / np.ptp(q[:, :2], axis=0))
    offset = pos - obs.principal
    for _ in range(3):
        uv = project(vertices(s), obs.base, m, offset @ rot(a), np.zeros(2), s[N] / obs.dim)
        m *= np.mean(size / np.ptp(uv, axis=0))
        offset += (pos - obs.principal) - (uv.max(0) + uv.min(0)) / 2 @ rot(-a)
    return np.r_[0.0, 0.0, a, np.log(m), offset]


class Observation(ViewGeometry):
    def __init__(self, image, i):
        self.id = IDS[i]
        super().__init__(image, A[self.id])
        self.target = self.sample(min(360, len(self.outline) - 1))


def constraints(s):
    # Soft inequalities on the cabin taper, clearance and corner radius.
    w, h, f, b, c = s[:5]
    return np.r_[
        max(b + 3 - h, 0),
        max(2 * c + f - b, 0),
        np.maximum(s[10:13] + 4 - s[13:16], 0),
        np.maximum(s[16:19] - w, 0),
        np.maximum(-np.diff(s[10:13]), 0),
        np.maximum(np.diff(s[13:16]), 0),
        np.maximum(np.diff(s[16:19]), 0),
        0.035 * (s[[11, 14, 17]] - 0.35 * s[[10, 13, 16]] - 0.65 * s[[12, 15, 18]]),
    ]


class Problem:
    def __init__(self, observations, prior, parallel, flex=False):
        self.flex = flex
        self.obs = observations
        self.prior = prior
        self.parallel = parallel
        self.cached = None

    def evaluate(self, x):
        if self.cached is not None and np.array_equal(self.cached, x):
            return self.res, self.jac
        self.cached = x.copy()
        n = len(x)
        if self.flex:
            pts, basis = warp_points(FBASE + FBASIS @ x[:N], x, x[-4:], True)
        else:
            pts, basis = vertices(x), BASIS
        k = 0 if self.parallel else x[N]
        err = []
        rows = []
        self.rms = []
        for i, o in enumerate(self.obs):
            a = N + 1 + 6 * i
            p = x[a : a + 6]
            mag = np.exp(p[3])
            uv, jac = render(pts, o.base, p, o.principal, k, basis)
            e, d = contour_error(uv, jac, o.target, FPARTS if self.flex else PARTS)
            scale = 4.0 / mag
            self.rms.append(np.sqrt(np.mean(e**2)) / mag)
            mat = view_jacobian(d, n, N + 1, a)
            mat[:, a + 3] -= e
            if self.parallel:
                mat[:, N] = 0.0
            err.append(e * scale)
            rows.append(mat * scale)
        confidence = np.r_[1.0 / SIGMA, 1 / 0.24, np.tile([6, 6, 10, 0.8, 0.005, 0.005], len(self.obs))]
        ref = self.prior.copy()
        ref[N + 1 :: 6] = ref[N + 2 :: 6] = 0
        if self.flex:
            confidence = np.r_[confidence, [18.0] * 4]
            ref = np.r_[ref, np.zeros(4)]
        err.append(confidence * (x - ref))
        rows.append(np.diag(confidence))
        c = constraints(x)
        diff = np.zeros((len(c), n))
        for j in range(N):
            dx = x.copy()
            dx[j] += 1e-6
            diff[:, j] = (constraints(dx) - c) * 1e6
        err.append(c * 10)
        rows.append(diff * 10)
        self.res = np.concatenate(err)
        self.jac = np.vstack(rows)
        return self.res, self.jac

    def solve(self, x, steps=35, fixed=False):
        lo = np.r_[LOW, -0.01 if self.parallel else 0.05]
        hi = np.r_[HIGH, 0.01 if self.parallel else 1.15]
        for o in self.obs:
            lo = np.r_[lo, -0.38, -0.38, -0.44, -1, -0.48 * o.dim, -0.48 * o.dim]
            hi = np.r_[hi, 0.38, 0.38, 0.44, 4.5, 0.48 * o.dim, 0.48 * o.dim]
        if self.flex:
            lo = np.r_[lo, [-0.35] * 4]
            hi = np.r_[hi, [0.18] * 4]
        if fixed:
            for i in range(len(self.obs)):
                a = N + 1 + i * 6
                lo[a : a + 3] = self.prior[a : a + 3] - 0.000001
                hi[a : a + 3] = self.prior[a : a + 3] + 0.000001
        res = optimize(
            self.evaluate,
            np.clip(x, lo + 1e-6, hi - 1e-6),
            (lo, hi),
            steps,
            scale=1.35,
            ftol=2e-5,
            xtol=1e-6,
        )
        self.evaluate(res.x)
        return res.x, dict(iterations=res.nfev, cost=res.cost, outline_rms=self.rms)


def fit(obs, parallel=False, start=None, fixed=False):
    s, angles = init([o.image for o in obs], parallel)
    prior = np.r_[
        s, np.concatenate([camera_start(o, s, angles[i] if i < 3 else 0) for i, o in enumerate(obs)])
    ]
    x = prior.copy()
    if start is not None:
        x[: len(start)] = start
        for i in range((len(start) - N - 1) // 6, len(obs)):
            a = N + 1 + 6 * i
            x[a : a + 6] = camera_start(obs[i], start, 0)
    solver = Problem(obs, prior, parallel)
    sol, stats = solver.solve(x, fixed=fixed)
    # Nearly symmetric outlines can trap a frontal pose on the wrong side.
    if not fixed and start is None and max(stats["outline_rms"]) > 0.16:
        for sign in [-1, 1]:
            guess = prior.copy()
            guess[N + 1 : N + 3] = [0.08, sign * 0.14]
            guess[N + 7 : N + 9] = [-0.05, -0.08 * sign]
            other, trace = solver.solve(guess)
            if trace["cost"] < stats["cost"]:
                sol, stats = other, trace
            if max(stats["outline_rms"]) < 0.13:
                break
        if max(stats["outline_rms"]) > 0.16:
            # Try opposite elevation signs independently of the in-plane angle.
            for vertical, yaw in [(0.15, 0), (-0.15, 0), (0.13, 0.15), (0.13, -0.15)]:
                guess = prior.copy()
                for j in range(3):
                    guess[N + 1 + 6 * j : N + 3 + 6 * j] = [vertical, 0.0]
                if yaw:
                    guess[N + 1 : N + 3] = [0.0, yaw]
                other, trace = solver.solve(guess)
                if trace["cost"] < stats["cost"]:
                    sol, stats = other, trace
                if max(stats["outline_rms"]) < 0.13:
                    break
    return sol, stats


def flexible_fit(obs, parallel, x, stats):
    s, angles = init([o.image for o in obs], parallel)
    prior = np.r_[
        s, np.concatenate([camera_start(o, s, angles[i] if i < 3 else 0) for i, o in enumerate(obs)])
    ]
    solver = Problem(obs, prior, parallel, flex=True)
    best, trace = solver.solve(np.r_[x, np.zeros(4)])
    if max(trace["outline_rms"]) > 0.15:
        other, t = solver.solve(np.r_[prior, np.zeros(4)])
        if t["cost"] < trace["cost"]:
            best, trace = other, t
    if trace["cost"] < 0.9 * stats["cost"]:
        trace["base_cost"] = stats["cost"]
        trace["curvature"] = best[-4:].tolist()
        return best[:-4], trace
    return x, stats


def poses(x, obs):
    for i, o in enumerate(obs):
        a = N + 1 + 6 * i
        p = x[a : a + 6]
        R, _ = rotation(o.base, p[:3])
        m = np.exp(p[3])
        yield R, m, p[4:], o.principal, x[N] / o.dim


def rectify(obs, pose, x, y, z):
    R, m, offset, principal, k = pose
    pts = np.stack(np.broadcast_arrays(x, y, np.asarray(z)), axis=-1)
    uv = project(pts, R, m, offset, principal, k)
    rgb, mask = obs.image
    return cv.remap(rgb, uv.astype("f"), None, cv.INTER_LINEAR).mean(axis=-1)


def plane_map(o, pose, s):
    x, y = np.meshgrid(np.arange(0, 35, 0.125), np.arange(-18, 18, 0.125))
    return x, y, rectify(o, pose, x, y, s[3] - 0.5 * s[1])


def peak(profile, lo, hi, step=0.125):
    axis = np.arange(len(profile)) * step
    idx = np.flatnonzero((axis >= lo) & (axis <= hi))
    if not len(idx):
        return 0.0, 0.0
    slope = np.gradient(cv.GaussianBlur(profile[None, :], (13, 1), 1.85).ravel())
    j = idx[slope[idx].argmax()]
    close = np.abs(axis - axis[j]) < 0.45
    wt = np.maximum(slope[close], 0)
    return float(axis[close] @ wt / (wt.sum() + 1e-10)), float(slope[j] / step)


def opening(obs, p, s):
    """Locate an approximately rectangular, darker opening behind the cabin."""
    w = s[0]
    if s[13] > 21:
        return None
    x, y, g = plane_map(obs, p, s)
    profile = np.median(g[:, 144:192], axis=1)
    floor = np.median(profile[120:168])
    edges = []
    for sign in [1, -1]:
        half = profile[144::sign]
        b, rate = peak(half, 0.36 * w, 0.84 * w)
        if rate < 28 or np.median(half[int(8 * 0.76 * w) : int(8 * 0.90 * w)]) < floor + 24:
            return None
        edges.append(b)
    if abs(edges[0] - edges[1]) > 2:
        return None
    rear, rate = peak(np.median(g[124:164], axis=0), 25.0, 33.8)
    if rate < 26:
        return None
    # For a sloped back window, extrapolate to the widest waist section.
    return np.array([max(0.0, s[13] - (s[13] - s[14]) * 0.12), rear - 0.32, np.mean(edges) - 0.32])


def triangulate(o, p, s, box):
    """Intersect wall-to-floor transitions from the oblique view with the
    two vertical far walls. Ray direction varies across the image."""
    a, b, r = box
    z = s[3] - s[1] / 2
    R, m, offset, _, inv = p
    view = np.r_[-offset * inv, 1.0] @ R
    # view is camera position scaled by inverse projection distance
    rho = m * inv
    _, _, g = plane_map(o, p, s)
    mid = (a + b) / 2
    band = slice(round(8 * (mid - 2)), round(8 * (mid + 2)))
    prof = [np.median(g[128:160, :], axis=0), np.median(g[:, band], axis=1)]
    result = []
    for j, (left, right, origin) in enumerate([(a, b, 0), (-r, r, 18)]):
        sign = 1 if view[j] > rho * mid * (1 - j) else -1
        wall = left if sign > 0 else right
        dist = abs(view[j] - rho * wall)
        v = view[2] - rho * z
        if dist / max(0.01, v) < 0.16:
            continue
        f = prof[j]
        # Search inward, starting sufficiently far from the lip highlight.
        k = int(round((origin + wall) * 8))
        if k < 0 or k >= len(f):
            continue
        far = min((right - left) * 0.62, dist * 10 / (v + rho * 10))
        step, rate = peak(f[k::sign], 0.8, far)
        disparity = step + sign * (k / 8 - origin - wall)
        depth = disparity * v / max(0.001, dist - rho * disparity)
        if rate > 15 and 1.3 < depth < min(11, s[3] - s[2] - 0.35):
            result.append(dict(axis="xy"[j], depth=float(depth), slope=rate))
    return result


def solid(s, opening=None, depth=None, pitch=0.30, curve=None):
    """Sample an implicit solid, including interior features invisible to silhouettes."""
    w, h, f, b, c, r, x1, x2, extra, thickness = s[:10]
    grid = [np.arange(lo, hi, pitch, dtype="f") for lo, hi in [(-36, 36), (-23, 23), (-1, h + 2)]]
    x, y, z = np.ix_(*grid)
    c = min(c, (b - f) / 2)
    dx, dy, dz = abs(x) - L / 2 + c, abs(y) - w + c, abs(z - (b + f) * 0.5) - (b - f) * 0.5 + c
    main = np.sqrt(np.maximum(dx, 0) ** 2 + np.maximum(dy, 0) ** 2 + np.maximum(dz, 0) ** 2)
    main += np.minimum(np.maximum(np.maximum(dx, dy), dz), 0) - c
    if opening is not None and depth:
        a, end, rad = opening
        cut = np.maximum(np.maximum(a - x, x - end), np.maximum(abs(y) - rad, b - depth - z))
        main = np.maximum(main, -cut)

    def interp(j):
        return np.interp((z - b) / (h - b), LEVELS, s[j : j + 3])

    cab = np.maximum(
        np.maximum(interp(10) - x, x - interp(13)),
        np.maximum(abs(y) - interp(16), np.maximum(b - 1 - z, z - h)),
    )
    body = np.minimum(main, cab)
    # Wheel-well gap and inset are priors. The outline cannot observe the inner axle.
    tread = w + extra - abs(y)
    radial = np.hypot(np.minimum(abs(x - x1), abs(x - x2)), z - r) - r
    clearance = arch_gap(r)
    arch = np.maximum(radial - clearance, tread - thickness + 0.95)
    rubber = np.maximum(radial, np.maximum(-tread, tread - thickness))
    field = np.minimum(np.maximum(body, -arch), rubber)
    V, F = isosurface(field, pitch)
    mesh = trimesh.Trimesh(V, F, process=True)
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    if curve is not None:
        mesh.vertices = warp_points(mesh.vertices, s, curve)
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
    mesh.fix_normals()
    if mesh.body_count > 1:
        pieces = mesh.split(only_watertight=False)
        mesh = max(pieces, key=lambda v: v.volume)
    if not mesh.is_volume or mesh.extents[0] < L - 0.5:
        raise ValueError("形状を閉じられません。撮影方向や背景を確認してください。")
    return mesh


def estimate(read, *, length=70.0, parallel=False, force=False, limit=5, fixed=False, flexible=True):
    if not np.isfinite(length) or not 10 <= length <= 300:
        raise ValueError("全長は10〜300 mmで指定してください。")
    if limit not in (3, 4, 5):
        raise ValueError("撮影上限は3〜5枚です。")
    obs = [Observation(im, i) for i, im in enumerate(required(read, 3))]
    x = None
    stages = []
    ratio = length / L
    state = "ready"
    nxt = None
    region = []
    depth = None
    while True:
        n = len(obs)
        x, t = fit(obs, parallel, x, fixed=fixed)
        if flexible and max(t["outline_rms"]) > 0.16:
            x, t = flexible_fit(obs, parallel, x, t)
        ps = list(poses(x, obs))
        box = opening(obs[2], ps[2], x)
        rms = max(t["outline_rms"])
        evidence = []
        if box is not None:
            for j in range(3, n):
                for item in triangulate(obs[j], ps[j], x, box):
                    evidence.append(
                        dict(
                            shot=j + 1,
                            axis=item["axis"],
                            depth_mm=ratio * item["depth"],
                            slope=item["slope"],
                        )
                    )
        vals = np.array([item["depth_mm"] / ratio for item in evidence])
        agree = len(vals) >= 2 and np.ptp(vals) < 1.35
        if len(vals) >= 3 and not agree:
            vals = vals[abs(vals - np.median(vals)) < 0.9]
            agree = len(vals) >= 2
        stages.append(dict(n=n, **t, evidence=evidence))
        if rms > 1.35 and not (force and n < limit):
            state = "retake"
            nxt = int(np.argmax(t["outline_rms"]))
            message = SHOTS[nxt] + "の輪郭が車体モデルと合いません。向きや背景を確認してください。"
            break
        # A good fit to just three silhouettes is ambiguous when extra curvature
        # parameters are active. Validate that solution with an oblique view.
        needs_check = rms > 0.24 or x[16] > x[0] + 0.3 or ("curvature" in t and n == 3)
        if (force and n < limit) or (box is not None and not agree) or (needs_check and n < 5):
            if n >= limit:
                state = "uncertain"
                message = "枚数の上限に達しました。形状や凹みを確認してください。"
                break
            image = read(n)
            if image is None:
                state = "more"
                nxt = n
                message = (
                    ("荷台の深さを測ります。" if box is not None else "別の角度から輪郭を確認します。")
                    + "次は"
                    + SHOTS[n]
                    + "です。"
                )
                break
            obs.append(Observation(image, n))
            continue
        if agree:
            depth = float(np.median(vals))
            region = [dict(view=2, offset_mm=depth * ratio)]
        if needs_check:
            state = "uncertain"
            message = "輪郭にずれが残っています。車体と写真の一致を確認してください。"
        else:
            message = (
                "輪郭と荷台の奥行きを照合しました。" if region else "車体とカメラの推定が完了しました。"
            )
        break
    mesh = solid(x, box, depth, curve=t.get("curvature"))
    fit_size(mesh, length, 0)
    mesh = printable(mesh)
    log = []
    for j, (R, m, offset, principal, inv) in enumerate(ps):
        log.append(
            dict(
                id=obs[j].id,
                rotation=R.tolist(),
                center_px=(principal + offset).tolist(),
                px_per_mm=m / ratio,
                roll=np.degrees(x[N + 3 + j * 6]),
                focal_px=1.0 / inv if inv > 0 else None,
                tilt=float(np.degrees(np.arccos((R[2] @ obs[j].base[2]).clip(-1, 1)))),
            )
        )
    report = dict(
        status=state,
        message=message,
        used=n,
        ids=IDS[:n],
        pose=log,
        stages=stages,
        candidates=[] if box is None else [dict(opening_mm=(box * ratio).tolist())],
        next_index=nxt,
        next_shot=SHOTS[nxt] if nxt is not None else None,
        regions=region,
        scale_to_mm=1.0,
        projection="orthographic" if parallel else "pinhole",
        shape_mm=dict(zip(LABELS, x[:N] * ratio, strict=True)),
        assumed_arch_gap_mm=float(arch_gap(x[5]) * ratio),
        size_mm=mesh.extents.tolist(),
        triangles=len(mesh.faces),
    )
    return Result(mesh, report, [o.image for o in obs])


def recess_hint(report):
    """Offer a measured footprint only if multiview depth was unavailable."""
    if report["regions"] or not report["candidates"]:
        return
    shape = report["shape_mm"]
    a, b, radius = report["candidates"][0]["opening_mm"]
    return (
        2,
        np.array([(a + b) * 0.5, 0.0, shape["belt"] - shape["height"] * 0.5]),
        np.array([(b - a) * 0.5, radius]),
        np.eye(3),
        0.9 * (shape["belt"] - shape["clearance"]),
    )
