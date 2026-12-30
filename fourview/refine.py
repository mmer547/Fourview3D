"""Common post-fit camera calibration and regularised shape continuation."""

from dataclasses import dataclass, replace

import cv2 as cv
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from .geometry import roll_angle, rotation
from .native import rasterize


@dataclass
class Camera:
    R: np.ndarray
    m: float
    offset: np.ndarray
    f: float

    def step(self, x, zoom):
        return Camera(
            Rotation.from_rotvec(x[:3]).as_matrix() @ self.R,
            self.m * np.exp(x[3]),
            self.offset + x[4:6],
            self.f * np.exp(zoom),
        )

    def normalized(self, center, scale):
        q = self.m * (self.R @ center)
        den = 1 - q[2] / self.f
        return replace(self, m=self.m / (scale * den), offset=(self.offset + q[:2]) / den)

    def apply(self, v):
        q = (v @ self.R.T) * self.m
        inv = 1.0 / np.maximum(0.15, 1 - q[:, 2] / self.f)
        return (q[:, :2] + self.offset) * inv[:, None], q[:, 2] * inv

    @classmethod
    def from_record(cls, r, shape):
        return cls(
            np.array(r["rotation"]),
            r["px_per_mm"],
            np.array(r["center_px"]) - (np.array(shape[::-1]) - 1) * 0.5,
            r["focal_px"] or np.inf,
        )


def cameras(r, views):
    return [Camera.from_record(p, mask.shape) for p, (_, mask) in zip(r["pose"], views, strict=True)]


def articulated(cams, obs, k):
    return [
        Camera(rotation(o.base, p[:3])[0], np.exp(p[3]), p[4:6], o.dim / k)
        for o, p in zip(obs, cams, strict=True)
    ]


def coefficients(camera, q, uv, grad):
    """Signed mask residual Jacobians at an active edge, keeping visibility fixed."""
    inv = 1.0 / np.maximum(0.15, 1 - q[:, 2] / camera.f)
    dot = np.sum(grad * uv, axis=1)
    d = np.column_stack((grad, dot / camera.f)) * inv[:, None]
    jac = np.column_stack((np.cross(q, d), np.sum(q * d, axis=1), d[:, :2], -q[:, 2] * d[:, 2]))
    return jac, (d @ camera.R) * camera.m


class Observation:
    def __init__(self, mask):
        self.mask = mask
        self.h, self.w = mask.shape
        self.c = (np.array(mask.shape[::-1]) - 1) / 2
        self.span = max(cv.boundingRect(mask)[2:])
        d = cv.distanceTransform(1 - mask, cv.DIST_L2, 5) - cv.distanceTransform(mask, cv.DIST_L2, 5)
        d -= np.sign(d) * 0.5
        smooth = cv.GaussianBlur(d, (5, 5), 0.78)
        self.field = np.stack([smooth, *np.gradient(smooth)[::-1]], axis=2)

    def constraint(self, mesh, camera, v, edges):
        uv, z = camera.apply(v)
        uv += self.c
        depth, face = rasterize(mesh, uv, self.mask.shape, z)
        visible = face >= 0
        match = np.count_nonzero(visible & (self.mask > 0)) / max(
            1, np.count_nonzero(visible | (self.mask > 0))
        )
        # The exact occluding edges separate oppositely oriented triangles.
        t = uv[mesh.faces]
        a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        side = a[:, 0] * b[:, 1] > a[:, 1] * b[:, 0]
        ends, adj = edges
        ix = ends[side[adj[:, 0]] != side[adj[:, 1]]]
        pq = uv[ix]
        length = np.linalg.norm(pq[:, 0] - pq[:, 1], axis=1)
        count = np.clip(np.ceil(length / 1.4), 1, 100).astype(int)
        ids = np.repeat(np.arange(len(ix)), count)
        alpha = (np.arange(len(ids)) - (np.cumsum(count) - count)[ids] + 0.5) / count[ids]
        a, b = ix[ids].T
        points = v[a] + alpha[:, None] * (v[b] - v[a])
        pos, zz = camera.apply(points)
        pos += self.c
        x, y = np.rint(pos).astype(int).T
        x = x.clip(0, self.w - 1)
        y = y.clip(0, self.h - 1)
        rim = cv.morphologyEx(visible.astype("uint8"), cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        front = cv.dilate(depth, np.ones((3, 3), np.uint8))
        take = (rim[y, x] > 0) & (zz >= front[y, x] - 0.095 * self.span)
        # OpenCV requires each remap dimension to be below 32767 pixels.
        # Subsample pathological, heavily tessellated silhouettes deterministically.
        indices = np.flatnonzero(take)
        if len(indices) < 10:
            return None
        if len(indices) > 16000:
            take = indices[np.linspace(0, len(indices) - 1, 16000, dtype=int)]
        measurements = cv.remap(
            self.field,
            pos[take, None, :].astype("f"),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )[:, 0]
        weights = length[ids[take]] / count[ids[take]]
        xyz = mesh.vertices[a[take]] + alpha[take, None] * (
            mesh.vertices[b[take]] - mesh.vertices[a[take]]
        )
        q = (points[take] @ camera.R.T) * camera.m
        J, D = coefficients(camera, q, pos[take] - self.c, measurements[:, 1:])
        return match, measurements[:, 0], weights, J, D, xyz


class Field:
    """A coarse tensor-product cubic displacement field. Mirrored observations
    share control points for symmetric components. Unsupported modes decay to zero."""

    def __init__(self, mesh, grid, symmetry):
        self.lo = mesh.bounds[0].copy()
        self.span = mesh.extents.copy()
        self.grid = np.array(grid)
        self.size = np.prod(grid)
        self.symmetry = symmetry
        self.mirror = None
        self.coef = np.zeros((self.size, 3))

    def basis(self, pts):
        u = np.clip((pts - self.lo) / self.span, 0, 1) * (self.grid - 1)

        def weights(x, n):
            d = np.abs(x[:, None] - np.arange(n))
            return (np.maximum(2 - d, 0) ** 3 - 4 * np.maximum(1 - d, 0) ** 3) / 6

        a, b, c = [weights(x, n) for x, n in zip(u.T, self.grid)]
        return (a[:, :, None, None] * b[:, None, :, None] * c[:, None, None, :]).reshape(len(u), -1)

    def jac(self, p, d):
        B = self.basis(p)
        return (B[:, :, None] * d[:, None, :]).reshape(len(p), -1)

    def tie(self, C):
        reflected = C.reshape(*self.grid, 3)[:, ::-1].reshape(-1, 3) * [1, -1, 1]
        return C + (reflected - C) * (0.5 * self.symmetry)

    @property
    def active(self):
        return np.any(self.coef) or self.mirror is not None

    def __call__(self, v):
        u = ((v - self.lo) / self.span * (self.grid - 1)).T
        C = self.coef.reshape(*self.grid, 3)
        delta = np.column_stack(
            [
                map_coordinates(C[..., i], u, order=3, mode="grid-constant", prefilter=False)
                for i in range(3)
            ]
        )
        if self.mirror is not None:
            delta += self.mirror.apply(v)
        return v + delta


@dataclass(frozen=True)
class Settings:
    grid: tuple = (6, 4, 4)
    symmetry: float = 0.0
    width: float = 0.006
    angle: float = 0.018
    zoom: float = 0.05
    prior: float = 0.0
    iterations: int = 3
    roll: float = 0.0


def improve(mesh, views, initial, settings, warp=None, nominal=None):
    """Calibrate the actual export mesh. No reference shapes or extra views."""
    masks = [Observation(mask) for _, mask in views]
    adj = mesh.face_adjacency
    edges = mesh.face_adjacency_edges, adj
    field = Field(mesh, settings.grid, settings.symmetry)
    length = max(mesh.extents)
    n = len(views)
    size = 6 * n + 1 + 3 * field.size
    bias = 6 * n + 1
    state = np.zeros(size)
    best = None
    sigmas = []
    ref = np.zeros(size)
    for j, o in enumerate(masks):
        sigmas.extend(
            [
                settings.angle,
                settings.angle,
                settings.angle * 0.45,
                0.009,
                o.span * 0.006,
                o.span * 0.006,
            ]
        )
        if nominal is not None:
            ref[6 * j : 6 * j + 3] = (
                settings.prior * Rotation.from_matrix(nominal[j] @ initial[j].R.T).as_rotvec()
            )
        if settings.roll and nominal is not None and j < 3:
            old = Rotation.from_matrix(initial[j].R @ nominal[j].T).as_euler("xyz")[2]
            evidence = np.radians(roll_angle(views[j], j)) - old
            if abs(evidence) < np.radians(3):
                ref[6 * j + 2] = settings.roll * evidence
                sigmas[6 * j + 2] = np.radians(0.20)
    sigma = np.r_[sigmas, settings.zoom, np.full(size - bias, length * settings.width)]
    for it in range(settings.iterations + 1):
        cams = [cam.step(state[6 * j : 6 * j + 6], state[6 * n]) for j, cam in enumerate(initial)]
        field.coef = state[bias:].reshape(-1, 3)
        vv = field(mesh.vertices) if it > 1 else mesh.vertices
        matches = []
        cost = 0.0
        H = np.eye(size)
        g = (state - ref) / sigma
        for j, (o, c) in enumerate(zip(masks, cams)):
            v = vv if warp is None else warp(j, vv)
            observation = o.constraint(mesh, c, v, edges)
            if observation is None:
                return None
            match, e, w, J, D, xyz = observation
            if w.sum() <= 0:
                return None
            matches.append(match)
            # Normalize the image losses per view, and bound the influence of outliers.
            tol = max(0.65, o.span * 0.003)
            cost += np.average(np.log1p((e / tol) ** 2), weights=w)
            m = np.column_stack((J, field.jac(xyz, D))) if it else J
            idx = np.r_[6 * j : 6 * j + 6, 6 * n : 6 * n + m.shape[1] - 6]
            wt = np.sqrt(w * 100 / max(w.sum(), 1) / (e * e + tol * tol))
            jac = m * (sigma[idx][None, :] * wt[:, None])
            H[np.ix_(idx, idx)] += jac.T @ jac
            g[idx] += jac.T @ (wt * e)
        criterion = np.mean(matches) + 0.30 * min(matches) - 0.004 * cost / n
        if it == 0:
            first = matches
        if (best is None or criterion > best[0]) and min(np.subtract(matches, first)) >= -0.004:
            best = criterion, it, cams, state.copy(), matches
        if it == settings.iterations:
            break
        step = np.linalg.solve(H, -g)
        state += sigma * np.clip(step, -1.6, 1.6)
        state[bias:] = field.tie(state[bias:].reshape(-1, 3)).ravel()
    _, it, cams, state, matches = best
    field.coef = state[bias:].reshape(-1, 3)
    return field, cams, dict(iteration=it, before=first, after=matches)


def rotational_axis(mesh):
    # An infinitesimal turn about a symmetry axis is tangent to the surface.
    score = np.average(
        np.abs(np.cross(mesh.triangles_center, mesh.face_normals)), axis=0, weights=mesh.area_faces
    )
    axis = int(np.argmin(score))
    return axis if score[axis] < 0.003 * max(mesh.extents) else None


def axial_pose(cam, base, axis):
    # Fix the unobserved rotation to the least departure from the shot direction.
    # Maximise trace(base.T @ R @ turn(theta)) over a single angle.
    b = base.T @ cam.R
    j, k = (axis + 1) % 3, (axis + 2) % 3
    theta = np.arctan2(b[j, k] - b[k, j], b[j, j] + b[k, k])
    return replace(cam, R=cam.R @ Rotation.from_rotvec(np.eye(3)[axis] * theta).as_matrix())


def policy(target, profile, quality):
    if target == "lens":
        if min(quality) < 0.954 or np.mean(quality) < 0.98:
            return Settings(symmetry=1.0, width=0.009, angle=0.022, prior=0.12, roll=0.85, iterations=4)
        return Settings(symmetry=1.0, width=0.004, angle=0.009, zoom=0.017, prior=0.05)
    if target == "figure":
        return Settings(grid=(3, 6, 8), symmetry=0.35, width=0.003, angle=0.009, zoom=0.02, prior=0.08)
    rigid = profile in ("vessel", "round", "plate", "lathe")
    return Settings(
        grid=(5, 5, 5), symmetry=0.35, width=0.000001 if rigid else 0.005, angle=0.021, prior=0.17
    )


def solve(mesh, views, initial, nominal, target, profile, quality, warp=None, *, stable=False):
    settings = policy(target, profile, quality)
    axis = rotational_axis(mesh) if target == "objects" else None
    start = initial
    if axis is not None:
        start = [axial_pose(c, b, axis) for c, b in zip(initial, nominal)]
    clean = stable or (quality is not None and min(quality) > 0.992 and np.mean(quality) > 0.995)
    fitted = None if clean else improve(mesh, views, start, settings, warp, nominal)
    if fitted is None:
        field = Field(mesh, settings.grid, settings.symmetry)
        cams = start
        meta = dict(iteration=0)
    else:
        field, cams, meta = fitted
    if target == "objects" and profile in ("round", "plate", "vessel", "lathe"):
        field.coef *= 0
    if target == "figure" or profile == "hull":
        mirror = Mirror(mesh, 0.55 if target == "figure" else 0.4)
        if mirror.delta is not None:
            field.mirror = mirror
    meta["stable_initial_fit"] = bool(clean)
    meta["bilateral"] = field.mirror is not None
    meta["symmetry_axis"] = axis
    return field, cams, meta


class Mirror:
    """Soft bilateral completion. Only compare nearby, similarly oriented patches."""

    def __init__(self, mesh, weight):
        from scipy.ndimage import gaussian_filter
        from scipy.spatial import cKDTree

        self.delta = None
        v = mesh.vertices
        center = mesh.bounds.mean(0)
        flip = np.array([1.0, -1.0, 1.0])
        dist, idx = cKDTree(v).query((v - center) * flip + center)
        scale = max(mesh.extents)
        if not 0.0001 < np.mean(dist) / scale < 0.04:
            return
        n = mesh.vertex_normals
        # Take the normal component so different tessellations don't slide the surface.
        gap = np.einsum("ni,ni->n", v[idx] * flip + center * (1 - flip) - v, n)
        valid = (dist < 0.07 * scale) & ((n * (n[idx] * flip)).sum(1) > 0.45)
        if np.mean(valid) < 0.7:
            return
        raw = n * (gap * valid)[:, None]
        self.spacing = scale * 0.028
        self.origin = v.min(0) - 3 * self.spacing
        p = (v - self.origin) / self.spacing
        ind = np.rint(p).astype(int)
        dims = ind.max(0) + 4
        index = np.ravel_multi_index(ind.T, dims)

        def blur(val):
            x = np.bincount(index, weights=val, minlength=np.prod(dims)).reshape(dims)
            return gaussian_filter(x, 1.1)

        self.delta = np.stack([blur(c * weight) for c in raw.T])
        self.mass = blur(np.ones(len(p)))

    def apply(self, v):
        u = ((v - self.origin) / self.spacing).T

        def sample(x):
            return map_coordinates(x, u, order=1)

        return (
            np.stack([sample(c) for c in self.delta], 1) / np.maximum(sample(self.mass), 1e-6)[:, None]
        )


def record(c, view, base):
    principal = (np.array(view[1].shape[::-1]) - 1) * 0.5
    angles = Rotation.from_matrix(c.R @ base.T).as_euler("xyz", degrees=True)
    return dict(
        rotation=c.R.tolist(),
        center_px=(c.offset + principal).tolist(),
        principal_px=principal.tolist(),
        px_per_mm=float(c.m),
        focal_px=float(c.f) if np.isfinite(c.f) else None,
        roll=float(angles[2]),
        tilt=float(np.degrees(np.arccos(np.clip(c.R[2] @ base[2], -1, 1)))),
    )


def refine_rigid(result, target, options):
    """Model adapters select priors. This is the one camera/mesh update for rigid exports."""
    import trimesh

    from .diagnostics import reproject
    from .geometry import A
    from .mesh import fit_size, stl_check

    r = result.report
    nominal = A[r["ids"]]
    old = cameras(r, result.views)
    if options.get("fixed"):
        r["refinement"] = dict(skipped="fixed")
        return
    profile = r.get("shape")
    quality = np.array(r["mask_iou_pct"]) * 0.01
    field, cams, meta = solve(result.mesh, result.views, old, nominal, target, profile, quality)
    meta["initial_mask_pct"] = r["mask_iou_pct"]
    r["refinement"] = meta
    if field.active:
        m = result.mesh
        new = trimesh.Trimesh(field(m.vertices), m.faces, process=False)
        axis = 0 if target == "lens" else dict(longest=None, x=0, y=1, z=2)[r["axis"]]
        length = options.get("length", 70)
        center, scale = fit_size(new, length, axis, center=True)
        try:
            data, test = stl_check(new)
        except ValueError:
            meta["skipped"] = "unsafe_surface"
            return
        result.mesh = new
        result.files["model.stl"] = data
        r["size_mm"] = test.extents.tolist()
        cams = [c.normalized(center, scale) for c in cams]
    if field.active or meta["iteration"] or meta["symmetry_axis"] is not None:
        for row, c, view, base in zip(r["pose"], cams, result.views, nominal, strict=True):
            row.update(record(c, view, base))
        if meta["iteration"] and r.get("focal_source") == "nominal":
            r["focal_source"] = "refined_from_nominal"
        r["mask_iou_pct"] = reproject(result)
        if "mask_iou" in r:
            r["mask_iou"] = [v / 100 for v in r["mask_iou_pct"]]
