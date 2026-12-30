"""Category-independent silhouette reconstruction. No scene IDs or reference data."""

import cv2 as cv
import numpy as np
import trimesh
from scipy import ndimage as nd

from ..capture import IDS, SHOTS, ViewGeometry, required
from ..geometry import (
    A,
    contour_error,
    frame,
    intersect_plane,
    optimize,
    project_view,
    projection_jacobian,
    roll_angle,
    rot,
    rotation,
    view_jacobian,
)
from ..mesh import fit_size, isosurface, printable
from ..native import mask_overlap, rasterize
from ..outline import rounded_support
from ..result import Result

LABELS = {
    "vessel": "円筒容器",
    "round": "角丸立体",
    "lathe": "回転体",
    "plate": "平板・貫通穴",
    "hull": "自由形状",
}
AXES = ["longest", "x", "y", "z"]


def sample(points, n):
    return points[np.linspace(0, len(points), min(n, len(points)), endpoint=False, dtype=int)]


class View(ViewGeometry):
    def __init__(self, image, i):
        super().__init__(image, A[IDS[i]])
        self.roll = np.deg2rad(roll_angle(image, i)) if i < 3 else 0.0
        self.center, self.wh = frame(image, np.degrees(self.roll))
        cont = self.contours
        self.holes = [
            a[:, ::-1]
            for a in cont[1:]
            if cv.contourArea(a.astype("f")) > max(6, 0.002 * self.mask.sum())
        ]
        self.target = sample(self.outline, 225)
        self.refined = self.sample(225)
        self.query = np.vstack([sample(self.outline, 88)] + [sample(h, 28) for h in self.holes[:5]])
        self.area = self.mask.sum()
        if min(self.wh) < 14 or max(self.wh) > 20 * min(self.wh):
            raise ValueError("対象が小さすぎるか、極端に細く写っています。撮影方向を確認してください。")
        self.filled = cv.contourArea(self.outline.astype("f"))
        self.solidity = self.filled / cv.contourArea(cv.convexHull(self.outline.astype("f")))
        self.scale = np.linalg.norm(self.wh)
        # A signed distance in pixels with a zero crossing between pixel centers.
        D = cv.distanceTransform(1 - self.mask, cv.DIST_L2, 5) - cv.distanceTransform(
            self.mask, cv.DIST_L2, 5
        )
        D -= np.sign(D) * 0.5
        self.sdf = D
        self.smooth = cv.GaussianBlur(D, (5, 5), 1.0)
        self.gradient = np.stack(np.gradient(self.smooth)[::-1], axis=-1)


def initial_dims(obs):
    # Solve for log aspect ratios jointly, using arbitrary image scales.
    mat = np.array([[0, 1, -1], [1, 0, -1], [1, -1, 0]], float)
    ratio = [np.log(o.wh[0] / o.wh[1]) for o in obs[:3]]
    dims = np.exp(np.linalg.lstsq(mat, ratio, rcond=None)[0])
    return np.clip(dims / dims.max(), 0.05, 1.0)


def project(xyz, o, k, cam):
    return project_view(xyz, o, cam, k)


def projection_jac(v, basis, o, k, cam):
    return projection_jacobian(v, basis, o.base, cam, o.c, k, o.dim)


def camera_init(o, v, k):
    # Align the bounding rectangle after the initial roll estimate.
    B = rot(o.roll)
    q = v @ o.base.T
    m = np.mean(o.wh / np.maximum(0.03, np.ptp(q[:, :2], axis=0)))
    p = np.r_[0.0, 0.0, o.roll, np.log(m), o.center - o.c]
    for _ in range(4):
        xy = (project(v, o, k, p) - o.center) @ B
        p[3] += np.log(np.clip(np.mean(o.wh / np.maximum(1, np.ptp(xy, axis=0))), 0.7, 1.35)) * 0.8
        p[4:] -= (xy.max(0) + xy.min(0)) * 0.45 @ B.T
    return p


def field_mesh(field, origin, step):
    # Sealed, single-component isosurface. Preserve holes that pass through it.
    if not np.any(field < 0):
        raise ValueError("輪郭の交差がありません。方向と余白を確認してください。")
    f = np.pad(np.array(field, dtype="f"), 1, constant_values=step)
    f[abs(f) < step * 1.0e-3] = step * 1.0e-3
    v, t = isosurface(f, step)
    mesh = trimesh.Trimesh(v + origin - step, t)
    mesh.fix_normals()
    if mesh.body_count > 1:
        mesh = max(mesh.split(only_watertight=False), key=lambda x: abs(x.volume))
    if not mesh.is_volume:
        raise ValueError("閉じた立体を生成できません。背景と向きを確認してください。")
    return mesh


def grid(dims, res=156):
    step = 2.0 / res
    size = np.ceil(np.array(dims) / step).astype(int) + 3
    coords = [np.arange(-s, s + 1, dtype="f") * step for s in size]
    return np.ix_(*coords), -size * step, step


class Rounded:
    name = "round"

    def __init__(self, obs, dims):
        self.init = np.r_[dims, 0.38]
        self.lo = [0.035] * 3 + [0.001]
        self.hi = [1.35] * 3 + [0.99998]
        self.sig = [0.20, 0.20, 0.20, 0.45]
        self.sign, self.delta = rounded_support(9)
        self.parts = [(0, len(self.sign))]

    def points(self, s):
        j = int(np.argmin(s[:3]))
        r = s[j] * s[3]
        v = self.sign * s[:3] + self.delta * r
        jac = np.zeros(v.shape + (4,))
        jac[:, :, :3] = np.eye(3)[None] * self.sign[:, :, None]
        jac[:, :, j] += self.delta * s[3]
        jac[:, :, 3] = self.delta * s[j]
        return v, jac

    def reg(self, s):
        i = np.argmax(s[:3])
        return [(s[i] - 1) * 300], np.eye(4)[[i]] * 300

    def mesh(self, s):
        r = s[3] * min(s[:3])
        (x, y, z), origin, step = grid(s[:3])
        a, b, c = [abs(t) - h + r for t, h in zip((x, y, z), s[:3])]
        f = (
            np.sqrt(np.maximum(a, 0) ** 2 + np.maximum(b, 0) ** 2 + np.maximum(c, 0) ** 2)
            + np.minimum(np.maximum(a, np.maximum(b, c)), 0)
            - r
        )
        return field_mesh(f, origin, step)


def width_profile(o, n):
    p = (o.outline - o.center) @ rot(o.roll)
    frac = 0.5 - p[:, 1] / o.wh[1]
    w = [np.ptp(p[abs(frac - t) < 0.8 / (n - 1), 0]) for t in np.linspace(0, 1, n)]
    return np.array(w) / o.wh[1]


class Lathe:
    """A piecewise linear radius function, fitted from photographs about vertical Z."""

    name = "lathe"

    def __init__(self, obs, dims, n=25):
        self.t = np.linspace(-1, 1, n)
        self.init = np.clip(np.mean([width_profile(o, n) for o in obs[:2]], axis=0), 0.025, 1.15)
        self.lo = [0.01] * n
        self.hi = [1.4] * n
        self.sig = 0.25
        t = np.arange(48) * np.pi / 24
        self.axis = np.column_stack((np.cos(t), np.sin(t)))
        self.parts = [(j * 48, (j + 2) * 48) for j in range(n - 1)]
        self.jac = np.zeros((48 * n, 3, n))
        for j in range(n):
            self.jac[j * 48 : (j + 1) * 48, :2, j] = self.axis
        self.smooth = np.diff(np.eye(n), 2, axis=0) * 23.0

    def points(self, s):
        xy = (s[:, None, None] * self.axis).reshape(-1, 2)
        return np.column_stack((xy, np.repeat(self.t, 48))), self.jac

    def reg(self, s):
        return self.smooth @ s, self.smooth

    def mesh(self, s):
        profile = np.vstack(([0, -1], np.column_stack((s, self.t)), [0, 1]))
        return trimesh.creation.revolve(profile, sections=128)


def fit_model(model, obs):
    n = len(model.init)
    pts = model.points(model.init)[0]
    initial = np.r_[model.init, 0.5, np.concatenate([camera_init(o, pts, 0.5) for o in obs])]
    lower = list(model.lo) + [0.12]
    upper = list(model.hi) + [1.12]
    weights = list(np.broadcast_to(1.0 / np.asarray(model.sig), (n,))) + [5.0]
    for o in obs:
        lower.extend([-0.28, -0.28, -0.37, 1.0, -0.42 * o.dim, -0.42 * o.dim])
        upper.extend([0.28, 0.28, 0.37, np.log(o.dim * 0.84), 0.42 * o.dim, 0.42 * o.dim])
        weights.extend([10.0, 10.0, 19.0, 1.5, 0.005, 0.005])
    weights = np.array(weights)
    old = None

    def compute(x):
        nonlocal old
        if old is not None and np.array_equal(x, old[0]):
            return old[1:]
        pts, basis = model.points(x[:n])
        e = []
        J = []
        rms = []
        for i, o in enumerate(obs):
            a = n + 1 + i * 6
            uv, jac = projection_jac(pts, basis, o, x[n], x[a : a + 6])
            err, d = contour_error(
                uv,
                jac,
                model.targets[i]
                if hasattr(model, "targets")
                else (o.refined if isinstance(model, Rounded) else o.target),
                model.parts,
            )
            gain = 220 / o.scale
            e.append(err * gain)
            rms.append(float(np.sqrt(np.mean(err**2)) / o.scale))
            mat = view_jacobian(d, len(x), n + 1, a)
            J.append(mat * gain)
        e.append((x - initial) * weights)
        J.append(np.diag(weights))
        r, j = model.reg(x[:n])
        e.append(r)
        J.append(np.pad(j, ((0, 0), (0, len(x) - n))))
        old = x.copy(), np.concatenate(e), np.vstack(J), rms
        return old[1:]

    def solve(start):
        return optimize(
            compute,
            np.clip(start, np.array(lower) + 1e-5, np.array(upper) - 1e-5),
            (lower, upper),
            26,
            ftol=1.0e-5,
        )

    sol = solve(initial)
    # Broad faces can hide the sign of a small rotation. Try both elevations.
    if isinstance(model, (Rounded, Plate)) and max(compute(sol.x)[2]) > 0.004:
        for ax, ay in [(0.09, 0), (-0.09, 0), (0, 0.10), (0, -0.10)]:
            guess = initial.copy()
            guess[n + 1 : n + 19 : 6] = ax
            guess[n + 2 : n + 19 : 6] = ay
            other = solve(guess)
            if other.cost < sol.cost:
                sol = other
            if max(compute(sol.x)[2]) < 0.0025:
                break
    return sol.x[:n], sol.x[n], sol.x[n + 1 :].reshape(-1, 6), compute(sol.x)[2]


def envelope(pts):
    """Arclength samples, including straight sections of a convex polygon."""
    a = cv.convexHull(pts.astype("f")).reshape(-1, 2)
    vec = np.roll(a, -1, axis=0) - a
    t = np.r_[0.0, np.cumsum(np.linalg.norm(vec, axis=1))]
    u = np.linspace(0, t[-1], 195, endpoint=False)
    return np.stack([np.interp(u, t, np.r_[v, v[0]]) for v in a.T], axis=-1)


class Plate:
    """Free XY cross section with a common thickness and visible cutouts."""

    name = "plate"

    def __init__(self, obs, dims):
        top = obs[2]
        self.top = top
        self.init = dims.copy()
        self.init[:2] = top.wh / top.wh.max()
        self.lo = [0.05, 0.05, 0.018]
        self.hi = [1.15, 1.15, 0.7]
        self.sig = [0.02, 0.02, 0.12]

        def profile(points):
            return (points - top.center) @ rot(top.roll) / top.wh * [2.0, -2.0]

        self.outer = profile(top.outline)
        self.inner = [profile(h) for h in top.holes]
        poly = cv.convexHull(self.outer.astype("f")).reshape(-1, 2)
        self.xyz = np.vstack([np.column_stack((poly, np.ones(len(poly)) * side)) for side in [-1, 1]])
        self.jac = np.eye(3)[None] * self.xyz[:, :, None]
        self.parts = [(0, len(self.xyz))]
        self.targets = [envelope(o.outline) for o in obs]

    def points(self, s):
        return self.xyz * s, self.jac

    def reg(self, s):
        return (s[:2] - self.init[:2]) * 210, np.eye(3)[:2] * 210

    def mesh(self, s, k, p):
        # A hole is bounded by both sides of the plate. Estimate the less
        # visible back edge using magnification at its depth.
        (x, y, z), origin, step = grid(s, 164)
        shape = (len(x), y.shape[1])
        scale = 4
        img = np.zeros(tuple(i * scale for i in shape), np.uint8)

        def draw(contour, value):
            xy = ((contour * s[:2] - origin[:2]) / step + 0.5) * scale - 0.5
            cv.fillPoly(img, [np.int32(np.rint(xy[:, ::-1]))], value)

        draw(self.outer, 1)
        frac = min(0.18, s[2] * np.exp(p[2, 3]) * k / self.top.dim)
        for h in self.inner:
            draw(h * (1 + frac) / (1 - frac), 0)
        sdf = cv.distanceTransform(1 - img, cv.DIST_L2, 5) - cv.distanceTransform(img, cv.DIST_L2, 5)
        plane = cv.resize(sdf, shape[::-1], interpolation=cv.INTER_AREA) * step / scale
        plane = cv.GaussianBlur(plane, (5, 5), 0.7)
        return field_mesh(np.maximum(plane[:, :, None], abs(z) - s[2]), origin, step)


def mask_iou(mesh, o, k, p):
    uv = project(mesh.vertices, o, k, p)
    _, face = rasterize(mesh, uv, o.mask.shape)
    return mask_overlap(face >= 0, o.mask)


def ray_points(o, p, k, z):
    R, dR = rotation(o.base, p[:3])
    uv = o.query - o.c
    xy = (uv - p[4:]) * np.exp(-p[3])
    q = np.empty((len(xy), len(z), 3))
    q[:, :, :2] = xy[:, None, :] - uv[:, None, :] * (z * k / o.dim)[:, None]
    q[:, :, 2] = z
    return q @ R, q, xy, R, dR


def consistency(obs, params, k):
    """For each observed silhouette ray, find its least violation in the other views.
    Active depth and mask define a piecewise differentiable visual hull loss."""
    cams = params.reshape(-1, 6)
    e = []
    jac = []
    grid_z = np.linspace(-1.38, 1.38, 73)
    matrices = [rotation(o.base, p[:3]) for o, p in zip(obs, cams)]
    for i, (o, src) in enumerate(zip(obs, cams)):
        points, local, xy, Rs, dRs = ray_points(o, src, k, grid_z)
        candidates = []
        for j, (t, p) in enumerate(zip(obs, cams)):
            if j == i:
                continue
            uv = project(points, t, k, p)
            dis = cv.remap(
                t.smooth, uv.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
            )
            candidates.append((j, dis * (220 / t.scale)))
        scores = np.stack([v for _, v in candidates])
        rows = np.arange(len(points))
        depth = scores.max(0).argmin(1)
        active = scores[:, rows, depth].argmax(0)
        err = scores[active, rows, depth]
        residual = np.maximum(0.0, err - 0.45)
        mat = np.zeros((len(rows), params.size))
        for b, (j, _) in enumerate(candidates):
            sel = rows[(active == b) & (residual > 0)]
            if not len(sel):
                continue
            t, p = obs[j], cams[j]
            X = points[sel, depth[sel]]
            Y = local[sel, depth[sel]]
            R, dR = matrices[j]
            m = np.exp(p[3])
            q = X @ R.T
            den = np.maximum(0.15, 1.0 - q[:, 2, None] * m * k / t.dim)
            uv = (q[:, :2] * m + p[4:]) / den
            G = (
                cv.remap(
                    t.gradient,
                    (uv + t.c).astype("f")[:, None, :],
                    None,
                    cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE,
                ).reshape(-1, 2)
                * 220
                / t.scale
            )
            grad = np.column_stack([G, (G * uv).sum(1) * k / t.dim]) * m / den
            world = grad @ R
            a = j * 6
            c = i * 6
            for r in range(3):
                mat[sel, a + r] = (grad * (X @ dR[r].T)).sum(1)
                mat[sel, c + r] = (world * (Y @ dRs[r])).sum(1)
            mat[sel, a + 3] = (grad * q).sum(1)
            mat[sel, a + 4 : a + 6] = grad[:, :2] / m
            back = world @ Rs[:2].T
            mat[sel, c + 3] = -(back * xy[sel]).sum(1)
            mat[sel, c + 4 : c + 6] = -back * np.exp(-src[3])
        e.append(residual)
        jac.append(mat)
    return np.concatenate(e), np.vstack(jac)


def refine_free(obs, initial, k):
    init = initial.ravel()
    weights = np.concatenate(
        [[44, 44, 95 if j < 3 else 42, 70, 700 / o.scale, 700 / o.scale] for j, o in enumerate(obs)]
    )
    prev = None

    def calc(x):
        nonlocal prev
        if prev is None or not np.array_equal(prev[0], x):
            e, J = consistency(obs, x, k)
            prev = x.copy(), np.r_[e, (x - init) * weights], np.vstack([J, np.diag(weights)])
        return prev[1:]

    dx = np.concatenate(
        [
            [0.16, 0.16, 0.08 if i < 3 else 0.17, 0.16, 0.12 * o.scale, 0.12 * o.scale]
            for i, o in enumerate(obs)
        ]
    )
    sol = optimize(calc, init, (init - dx, init + dx), 16, scale=2.0)
    return sol.x.reshape(-1, 6)


def carve(obs, cams, k, dims, res=140):
    coords, origin, step = grid(dims * 1.20 + 0.055, res)
    shape = tuple(t.size for t in coords)
    field = np.full(shape, -4.0, np.float32)
    xy = np.stack(np.broadcast_arrays(*coords), axis=-1)
    # Keep OpenCV remaps below their signed-16-bit size limit.
    chunk = max(1, 30000 // shape[1])
    for o, p in zip(obs, cams):
        R, _ = rotation(o.base, p[:3])
        m = np.exp(p[3])
        B = np.asarray(R.T * m, np.float32)
        for a in range(0, shape[0], chunk):
            xyz = xy[a : a + chunk]
            q = xyz.reshape(-1, shape[-1], 3) @ B
            uv = (q[:, :, :2] + p[4:].astype("f")) / np.maximum(
                0.15, 1 - q[:, :, 2:] * np.float32(k / o.dim)
            ) + o.c.astype("f")
            d = cv.remap(o.sdf, uv, None, cv.INTER_LINEAR, borderValue=float(o.dim))
            f = field[a : a + chunk]
            np.maximum(f, (d / m).reshape(f.shape), out=f)
    field = nd.gaussian_filter(field, 0.85)
    return field_mesh(field, origin, step)


def freeform(obs, dims, refine=True):
    # A nominal field of view keeps uncalibrated free-form camera estimation bounded.
    k = 0.5
    box = (np.array(list(np.ndindex(2, 2, 2))) * 2 - 1) * dims
    cams = np.stack([camera_init(o, box, k) for o in obs[:3]])
    if refine:
        cams = refine_free(obs[:3], cams, k)
    if len(obs) > 3:
        draft = carve(obs[:3], cams, k, dims, res=68)
        more = [camera_init(o, draft.vertices, k) for o in obs[3:]]
        cams = np.vstack([cams, *more])
        if refine:
            cams = refine_free(obs, cams, k)
    return carve(obs, cams, k, dims), cams, k


def build(obs, choice="auto"):
    dims = initial_dims(obs)
    holes = [len(o.holes) for o in obs[:3]]
    top = obs[2]
    tests = []
    if choice == "auto":
        if not any(holes) and min(o.solidity for o in obs[:3]) > 0.945:
            tests.append(Rounded)
        if (
            not any(holes)
            and abs(np.log(top.wh[0] / top.wh[1])) < 0.15
            and top.filled / top.wh.prod() < 0.86
            and dims[2] > 0.74
        ):
            tests.append(Lathe)
        if dims[2] < 0.56 and not any(holes[:2]) and min(o.solidity for o in obs[:2]) > 0.89:
            tests.append(Plate)
    elif choice in ("round", "lathe", "plate"):
        tests = [dict(round=Rounded, lathe=Lathe, plate=Plate)[choice]]
    for typ in tests:
        if typ is Plate:
            tube = annular_plate(obs)
            if tube is not None:
                return tube
        model = typ(obs, dims)
        s, k, cams, rms = fit_model(model, obs)
        if choice == "auto" and max(rms) > 0.023:
            continue
        mesh = model.mesh(s, k, cams) if typ == Plate else model.mesh(s)
        quality = [mask_iou(mesh, o, k, p) for o, p in zip(obs, cams)]
        # Adding radius samples is only useful when the coarser profile misses an outline.
        if typ is Lathe and min(quality) < 0.986:
            detail = Lathe(obs, dims, n=33)
            new_s, new_k, new_cams, _ = fit_model(detail, obs)
            candidate = detail.mesh(new_s)
            other = [mask_iou(candidate, o, new_k, p) for o, p in zip(obs, new_cams)]
            if min(other) > min(quality) + 0.002 and np.mean(other) > np.mean(quality):
                mesh, k, cams, quality = candidate, new_k, new_cams, other
        if choice == "auto" and min(quality) < (0.85 if typ == Plate else 0.915):
            continue
        return mesh, model.name, cams, k, quality
    mesh, cams, k = freeform(obs, dims)
    return mesh, "hull", cams, k, [mask_iou(mesh, o, k, p) for o, p in zip(obs, cams)]


def scale_for(mesh, length, axis):
    extent = mesh.extents.max() if axis == "longest" else mesh.extents[AXES.index(axis) - 1]
    return length / extent


class Cylinder:
    def __init__(self, views):
        self.init = np.array([np.mean([o.wh[1] / o.wh[0] for o in views[:2]])])
        self.sig = 0.24
        self.lo = [0.16]
        self.hi = [4.0]
        t = np.arange(100) * 2 * np.pi / 100
        ring = np.column_stack((np.cos(t), np.sin(t)))
        self.v = np.vstack([np.column_stack((ring, np.ones(len(t)) * sign)) for sign in [-1, 1]])
        self.j = np.zeros((len(self.v), 3, 1))
        self.j[:, 2, 0] = self.v[:, 2]
        self.parts = [(0, len(self.v))]

    def points(self, s):
        return self.v * [1.0, 1.0, s[0]], self.j

    def reg(self, s):
        return np.zeros(1), np.zeros((1, 1))


def annular_plate(obs):
    """Use the limiting face of a straight circular through-hole, if supported."""
    top = obs[2]
    if len(top.holes) != 1 or max(top.wh) / min(top.wh) > 1.08 or top.solidity < 0.98:
        return None
    hole = top.holes[0]
    if np.linalg.norm(hole.mean(0) - top.center) > 0.08 * min(top.wh):
        return None
    shape = Cylinder(obs)
    size, k, cams, rms = fit_model(shape, obs)
    if max(rms) > 0.004:
        return None
    half = size[0]
    radii = [
        np.linalg.norm(intersect_plane(hole, top, cams[2], k, z)[:, :2], axis=1) for z in (-half, half)
    ]
    boundary = np.maximum(*radii)
    inner = np.median(boundary)
    if not 0.05 < inner < 0.95 or np.quantile(abs(boundary - inner), 0.9) > 0.04:
        return None
    mesh = trimesh.creation.annulus(r_min=inner, r_max=1.0, height=2 * half, sections=160)
    quality = [mask_iou(mesh, o, k, p) for o, p in zip(obs, cams)]
    if min(quality) < 0.96:
        return None
    return mesh, "plate", cams, k, quality


def trimmed(o, i):
    rgb, mask = o.image
    if i == 0:
        return o
    if i == 1:
        # Find the contiguous group of columns spanning most of the height.
        mat = cv.getRotationMatrix2D(tuple(o.center), np.degrees(o.roll), 1)
        flat = cv.warpAffine(mask, mat, mask.shape[::-1], flags=cv.INTER_NEAREST)
        support = flat.sum(0) > 0.70 * o.wh[1]
        groups, _ = nd.label(support)
        if not support.any():
            raise ValueError("側面で円筒の胴体を切り分けられません。")
        valid = groups == 1 + np.bincount(groups)[1:].argmax()
        y, x = np.indices(mask.shape)
        coord = np.rint(mat[0, 0] * x + mat[0, 1] * y + mat[0, 2]).astype(int)
        mask = mask * valid[coord.clip(0, len(valid) - 1)]
    else:
        d = cv.distanceTransform(mask, cv.DIST_L2, 5)
        _, r, _, center = cv.minMaxLoc(d)
        disk = cv.circle(np.zeros_like(mask), center, int(np.ceil(r * 1.03)), 1, -1)
        mask = mask * disk
    view = View((rgb, mask), i)
    view.roll = o.roll
    if i == 2:
        dx, dy = o.center - np.array(center)
        if np.hypot(dx, dy) > 0.1 * r and abs(dy) < abs(dx) * 0.36:
            view.roll = np.arctan(dy / dx)
    view.center, view.wh = frame(view.image, np.degrees(view.roll))
    return view


def vessel(obs, length, axis, wall, bottom):
    core = [trimmed(o, i) for i, o in enumerate(obs[:3])]
    model = Cylinder(core)
    s, k, cams, _ = fit_model(model, core)
    h = s[0]
    # Estimate the handle cross section in the calibrated side plane.
    o = obs[1]
    p = cams[1]
    width = np.clip(o.wh[0] / core[1].wh[0] * 2 - 1 + 0.16, 1.20, 3.5)
    (x, y, z), origin, step = grid([width, 1.0, h], res=93 / max(1, h, width * 0.61))
    xz = np.stack(np.broadcast_arrays(x[:, 0], 0.0, z[0]), axis=-1)
    uv = project(xz, o, k, p)
    f = cv.remap(o.sdf, uv.astype("f"), None, cv.INTER_LINEAR, borderValue=float(o.dim)) / np.exp(p[3])
    tube = np.full(f.shape, 2.0)
    outside = abs(x[:, 0]) > 1.05
    # Estimate radius from local maxima of the interior distance.
    candidates = (f == nd.minimum_filter(f, 5)) & (f < -0.03) & outside
    has_handle = np.count_nonzero(outside & (f < -0.03)) > max(30, 0.009 / step**2)
    if has_handle:
        r = float(np.median(-f[candidates])) if candidates.any() else 0.10
        r = np.clip(r, 0.035, 0.35)
        tube = np.maximum(f + r, 0)
    radial = np.hypot(x, y)
    body = np.maximum(radial - 1, abs(z) - h)
    if has_handle:
        bow = np.maximum(np.hypot(tube[:, None, :], y) - r, 0.86 - abs(x))
        # The far plane of the rim can overhang the mid-plane in perspective.
        # Restrict the handle to the vertical span actually projecting beyond the wall.
        outside_rows = np.any((f < 0) & (abs(x[:, 0]) > 1.10), axis=0)
        if outside_rows.any():
            zhandle = z.ravel()[outside_rows]
            bow = np.maximum(bow, np.maximum(z - zhandle.max(), zhandle.min() - z))
            # Exclude the silhouette of the opposite outer wall.
            side = 1 if np.sum((x[:, 0] > 1.10) & (f < 0)) >= np.sum((x[:, 0] < -1.10) & (f < 0)) else -1
            bow = np.maximum(bow, 0.86 - side * x)
            body = np.minimum(body, bow)
    # Determine scale before removing interior volume.
    shell = field_mesh(body, origin, step)
    scale = scale_for(shell, length, axis)
    inner = 1.0 - wall / scale
    floor = -h + bottom / scale
    if inner <= step * 2 or floor >= h - step * 2 or min(bottom, wall) < step * 1.4 * scale:
        raise ValueError("肉厚・底厚が外形や解像度に合いません。指定した実寸を確認してください。")
    cut = np.minimum(inner - radial, z - floor)
    mesh = field_mesh(np.maximum(body, cut), origin, step)
    if len(obs) > 3:
        cams = np.vstack([cams, *[camera_init(o, mesh.vertices, k) for o in obs[3:]]])
    q = [mask_iou(mesh, v, k, cam) for v, cam in zip(obs, cams)]
    return mesh, "vessel", cams, k, q


def estimate(
    read, *, length=70.0, axis="longest", mode="auto", limit=5, force=False, wall=None, bottom=None
):
    """Length is one measured bounding dimension. No hard-coded size of the object."""
    if mode not in ("auto", "round", "lathe", "plate", "hull", "vessel"):
        raise ValueError("復元方法を確認してください。")
    if axis not in AXES:
        raise ValueError("寸法の方向を選択してください。")
    if not np.isfinite(length) or not 1 <= length <= 5000:
        raise ValueError("実寸は1〜5000 mmで指定してください。")
    if limit not in [3, 4, 5]:
        raise ValueError("撮影枚数は3〜5枚です。")
    if mode == "vessel" and (
        not wall or not bottom or not np.isfinite([wall, bottom]).all() or min(wall, bottom) <= 0
    ):
        raise ValueError("円筒容器には実測した肉厚と底厚が必要です。")
    obs = [View(im, i) for i, im in enumerate(required(read, 3))]
    status = "ready"
    stages = []
    next_index = None
    warning = "外から見えない凹みや内部の空洞は復元できません。"
    while True:
        n = len(obs)
        if mode == "vessel":
            mesh, name, cams, k, q = vessel(obs, length, axis, wall, bottom)
            warning = (
                "内側は入力した肉厚と底厚から推定しています。取っ手は側面写真に平行と仮定しています。"
            )
        else:
            mesh, name, cams, k, q = build(obs, mode)
        stages.append(dict(n=n, shape=name, mask_iou=q))
        weakest = min(q)
        extra = (
            (n < limit and force)
            or name == "hull"
            or (name in ("plate", "lathe") and n < 4)
            or (mode != "vessel" and weakest < (0.975 if n == 3 else 0.946))
        )
        if weakest < 0.68:
            next_index = int(np.argmin(q))
            status = "retake"
            message = SHOTS[next_index] + "の向き、余白、背景を確認してください。"
            break
        if not extra or n == limit:
            if (extra and n < 5) or weakest < 0.945 or name == "hull":
                status = "uncertain"
                message = "外形の概算です。細部や凹み、穴の位置を確認してください。"
            else:
                message = "指定寸法に合わせた外形が得られました。"
            break
        im = read(n)
        if im is None:
            next_index = n
            status = "more"
            message = "別方向から外形を確認します。次は" + SHOTS[n] + "です。"
            break
        obs.append(View(im, n))
    center, scale = fit_size(
        mesh, length, None if axis == "longest" else AXES.index(axis) - 1, center=True
    )
    mesh = printable(mesh)
    log = []
    for o, p in zip(obs, cams):
        R = rotation(o.base, p[:3])[0]
        m = np.exp(p[3])
        u = project(center, o, k, p)
        adjusted = m / (1 - (R @ center)[2] * m * k / o.dim)
        log.append(
            dict(
                rotation=R.tolist(),
                center_px=u.tolist(),
                principal_px=o.c.tolist(),
                px_per_mm=float(adjusted / scale),
                focal_px=float(o.dim / k),
                roll=np.degrees(p[2]),
                tilt=np.degrees(np.arccos(np.clip(R[2] @ o.base[2], -1, 1))),
            )
        )
    report = dict(
        status=status,
        used=n,
        ids=IDS[:n],
        next_index=next_index,
        next_shot=SHOTS[next_index] if next_index is not None else None,
        message=message,
        warning=warning,
        mode=mode,
        shape=name,
        shape_label=LABELS[name],
        axis=axis,
        dimension_mm=length,
        projection="pinhole",
        focal_source="nominal" if name == "hull" else "fitted",
        size_mm=mesh.extents.tolist(),
        triangles=len(mesh.faces),
        pose=log,
        stages=stages,
        mask_iou=q,
        through_holes=int(max(0, 1 - mesh.euler_number // 2)),
    )
    if mode == "vessel":
        report.update(wall_mm=wall, bottom_mm=bottom)
    return Result(mesh, report, [o.image for o in obs])
