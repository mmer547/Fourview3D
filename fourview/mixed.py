"""Image-constrained local deformation of mixed planar and curved surfaces."""

import cv2 as cv
import numpy as np
import trimesh
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import lsmr

from . import refine
from .diagnostics import reproject
from .mesh import fit_size, stl_check


class Lattice:
    """Quadratic B-splines with compact support, including at the model bounds."""

    def __init__(self, mesh, symmetry=None, resolution=16):
        self.lower = mesh.bounds[0].copy()
        self.step = max(mesh.extents) / resolution
        self.shape = np.ceil(mesh.extents / self.step).astype(int) + 3
        self.symmetry = symmetry
        self.center = mesh.bounds.mean(0)
        self.size = int(np.prod(self.shape)) * 3
        self.offsets = np.indices((3, 3, 3)).reshape(3, -1).T
        self.offsets = self.offsets @ np.array([self.shape[1] * self.shape[2], self.shape[2], 1])

    def rows(self, xyz, directions):
        u = (xyz - self.lower) / self.step + 1
        anchor = np.floor(u + 0.5).astype(int)
        t = u - anchor
        a, b, c = np.stack(
            (0.5 * (0.5 - t) ** 2, 0.75 - t * t, 0.5 * (0.5 + t) ** 2), axis=2
        ).transpose(1, 0, 2)
        b0 = (a[:, :, None, None] * b[:, None, :, None] * c[:, None, None, :]).reshape(len(xyz), 27)
        col = np.ravel_multi_index((anchor - 1).T, self.shape)[:, None] + self.offsets
        ids = (3 * col[:, :, None] + np.arange(3)).ravel()
        values = (b0[:, :, None] * directions[:, None, :]).ravel()
        return sparse.csr_matrix(
            (values, ids, np.arange(len(xyz) + 1) * 81), shape=(len(xyz), self.size)
        )

    def reflect(self, p):
        sign = np.ones(3)
        sign[self.symmetry] = -1
        return self.center + (p - self.center) * sign, sign

    def jac(self, xyz, directions):
        m = self.rows(xyz, directions)
        if self.symmetry is not None:
            p, s = self.reflect(xyz)
            m = (m + self.rows(p, directions * s)) * 0.5
        return m

    def displacement(self, xyz, weights):
        coeff = weights.reshape(*self.shape, 3)

        def sample(points):
            u = ((points - self.lower) / self.step + 1).T
            return np.column_stack(
                [map_coordinates(coeff[..., j], u, order=2, prefilter=False) for j in range(3)]
            )

        d = sample(xyz)
        if self.symmetry is not None:
            p, s = self.reflect(xyz)
            d = (d + sample(p) * s) * 0.5
        return d


def planar_regions(mesh):
    """Group adjacent, nearly aligned faces. Reject chains that turn into arcs."""
    ij = mesh.face_adjacency
    normals = mesh.face_normals
    area = mesh.area_faces
    align = np.einsum("ij,ij->i", normals[ij[:, 0]], normals[ij[:, 1]])
    a, b = ij[align > np.cos(np.deg2rad(2))].T
    graph = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(area),) * 2)
    _, labels = sparse.csgraph.connected_components(graph, directed=False)
    weights = np.bincount(labels, area)
    minimum = 0.004 * mesh.area
    patches = []
    for j in np.flatnonzero(weights > minimum):
        ids = np.flatnonzero(labels == j)
        n = np.average(normals[ids], axis=0, weights=area[ids])
        if np.linalg.norm(n) < 0.998:
            continue
        n /= np.linalg.norm(n)
        vertices = np.unique(mesh.faces[ids])
        pts = mesh.vertices[vertices]
        if np.std(pts @ n) > max(mesh.extents) * 0.002:
            continue
        patches.append((pts, n, weights[j] / mesh.area))
    return patches


def plane_rows(grid, patches):
    """Tie normal displacement across each plane, leaving tangential motion free."""
    rows = []
    for points, normal, share in patches:
        _, idx = np.unique(
            np.round((points - grid.lower) / (grid.step * 0.45)),
            axis=0,
            return_index=True,
        )
        p = points[idx]
        mat = grid.jac(p, np.broadcast_to(normal, p.shape))
        center = grid.jac(p.mean(0, keepdims=True), normal[None])
        rows.append((mat - sparse.vstack([center] * len(p))) * np.sqrt(share * 8000 / len(p)))
    if rows:
        return sparse.vstack(rows, format="csr")
    return sparse.csr_matrix((0, grid.size))


def boundary_support(rgb, o):
    """Contrast in a narrow band normal to the observed outline.

    A projected point may be far from the actual outline. Cache reliability
    at mask boundary pixels, then query at the closest measured contour.
    """
    if rgb is None:
        return None
    k = max(1.0, 0.002 * o.span)
    image = cv.GaussianBlur(rgb, (0, 0), 0.55 * k)
    band = np.abs(o.field[:, :, 0]) < 2.0 * k
    y, x = np.nonzero(band)
    if not len(y) or len(y) > 500000:
        return None
    p = np.column_stack((x, y)).astype("f")
    diff = o.field[band, 1:] * k

    def probe(sign):
        uv = (p + sign * diff).astype("f")
        return np.vstack(
            [
                cv.remap(
                    image,
                    b[:, None, :],
                    None,
                    cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE,
                )[:, 0]
                for b in np.array_split(uv, 1 + len(uv) // 30000)
            ]
        ).astype("f")

    # Split into OpenCV-sized batches in complex high-resolution images.
    contrast = np.linalg.norm(probe(1) - probe(-1), axis=1)
    strength = np.zeros(o.mask.shape, dtype="f")
    strength[band] = contrast**2 / (contrast**2 + 38.0**2)
    return cv.dilate(strength, np.ones((3, 3), np.uint8))


def candidate(mesh, views, cams, *, symmetry=None):
    grid = Lattice(mesh, symmetry)
    patches = planar_regions(mesh)
    planes = plane_rows(grid, patches)
    obs = [refine.Observation(m) for _, m in views]
    support = [boundary_support(rgb, o) for (rgb, _), o in zip(views, obs, strict=True)]
    edges = mesh.face_adjacency_edges, mesh.face_adjacency
    scale = max(mesh.extents)
    state = np.zeros(grid.size)
    best = None
    for it in range(4):
        v = mesh.vertices if not it else mesh.vertices + grid.displacement(mesh.vertices, state)
        scores = []
        mats = [planes]
        rhs = [np.zeros(planes.shape[0])]
        for o, c, contrast in zip(obs, cams, support, strict=True):
            row = o.constraint(mesh, c, v, edges)
            if row is None:
                return best
            overlap, residual, weight, _, direction, xyz = row
            scores.append(overlap)
            if it == 3:
                continue
            # Measure distances in units of model length. A robust loss keeps
            # cut-out noise and partial occlusions from driving the deformation.
            tol = max(0.8, o.span * 0.006)
            w = np.sqrt(weight * 600 / max(1, weight.sum()) / (1 + (residual / tol) ** 2)) / c.m
            if contrast is not None:
                points = xyz + grid.displacement(xyz, state) if it else xyz
                uv = c.apply(points)[0] + o.c
                x, y = np.rint(uv).astype(int).T
                grad = o.field[y.clip(0, o.h - 1), x.clip(0, o.w - 1), 1:]
                x, y = np.rint(uv - grad * residual[:, None]).astype(int).T
                confidence = contrast[y.clip(0, o.h - 1), x.clip(0, o.w - 1)]
                w *= np.sqrt(0.3 + 0.7 * confidence)
            A = grid.jac(xyz, direction * w[:, None])
            mats.append(A)
            rhs.append(A @ state - w * residual)
        if it == 0:
            before = np.array(scores)
        else:
            diff = np.array(scores) - before
            if (
                diff.min() >= -0.0015
                and diff.mean() > 0.0003
                and (best is None or diff.mean() > best[0])
            ):
                best = (
                    diff.mean(),
                    v,
                    dict(
                        planes=len(patches),
                        plane_area_pct=round(sum(p[2] for p in patches) * 100, 2),
                        iteration=it,
                        max_shift_mm=float(np.linalg.norm(v - mesh.vertices, axis=1).max()),
                    ),
                )
        if it == 3:
            break
        state = lsmr(
            sparse.vstack(mats, format="csr"),
            np.concatenate(rhs),
            damp=0.68,
            maxiter=32,
            atol=1e-5,
            btol=1e-5,
        )[0]
        # Bound the derivative of each component of the spline by the
        # corresponding maximum adjacent difference of the control vectors.
        nodes = state.reshape(*grid.shape, 3)
        bound = np.linalg.norm(
            [np.max(np.linalg.norm(np.diff(nodes, axis=i), axis=-1)) for i in range(3)]
        )
        state /= max(
            1.0,
            bound / (0.80 * grid.step),
            np.linalg.norm(nodes, axis=-1).max() / (0.04 * scale),
        )
    return best


def accept(result, m, meta, cams, axis, length):
    """Validate a proposal separately so rejection leaves the whole export intact."""
    from .result import Result

    poses = [dict(row) for row in result.report["pose"]]
    if length is not None:
        center, scale = fit_size(m, length, axis, center=True)
        for row, c, (_, mask) in zip(poses, cams, result.views, strict=True):
            norm = c.normalized(center, scale)
            row.update(
                center_px=(norm.offset + (np.array(mask.shape[::-1]) - 1) * 0.5).tolist(),
                px_per_mm=float(norm.m),
            )
        if meta["method"] == "rounded_body":
            for key in ("sphere_mm", "disk_mm", "support_error_mm"):
                meta[key] *= float(scale)
    binary, test = stl_check(m)
    if test.euler_number != result.mesh.euler_number:
        return False
    trial = Result(m, dict(pose=poses), result.views)
    after = reproject(trial)
    report = result.report
    before = report["mask_iou_pct"]
    delta = np.subtract(after, before)
    if meta["method"] == "rounded_body":
        # A visual hull can score almost perfectly on its input silhouettes
        # while bulging between them. Require tight agreement in every view.
        if min(after) < 96 or np.mean(after) < 98 or min(delta) < -1.5 or np.mean(delta) < -0.6:
            return False
    elif min(delta) < -0.16 or np.mean(delta) < 0.025:
        return False
    report["mixed"].update(meta, applied=True, before_mask_iou_pct=before)
    result.mesh = m
    result.files.update({k: v for k, v in trial.files.items() if k.startswith("check/")})
    result.files["model.stl"] = binary
    report.update(
        pose=poses,
        size_mm=test.extents.tolist(),
        triangles=len(m.faces),
        mask_iou_pct=after,
    )
    if "mask_iou" in report:
        report["mask_iou"] = [v / 100 for v in after]
    return True


def fit(result, *, axis=None, length=None, symmetry=None):
    """Shared rigid stage, with no extra image reads or access to reference shapes."""
    from .sections import convex_candidate

    report = result.report
    stage = dict(applied=False)
    report["mixed"] = stage
    edge = report.get("edges", {})
    if edge.get("applied"):
        # Structured sections are rounded before cutting the apertures. A
        # subsequent spatial warp could distort their straight inner walls.
        if edge.get("radius_mm"):
            stage.update(applied=True, method="section", radius_mm=edge["radius_mm"])
        else:
            stage["reason"] = "protected_edges"
        return
    mesh = result.mesh
    if report.get("shape") in ("vessel", "plate", "lathe"):
        stage["reason"] = "protected_profile"
        return
    if min(report["mask_iou_pct"]) < 80:
        stage["reason"] = "mask_quality"
        return
    cams = refine.cameras(report, result.views)
    ground = "board" in report
    try:
        # The silhouette hull can fit its source masks almost exactly yet
        # overfill the space between them. Check the 3-D support model first.
        clean = np.mean(report["mask_iou_pct"]) > 99.0
        proposal = None
        if ground or not clean:
            proposal = convex_candidate(mesh, result.views, cams, ground=ground)
        if proposal is not None and accept(result, *proposal, cams, axis, length):
            return
        if clean:
            stage["reason"] = "already_aligned"
            return
        found = candidate(mesh, result.views, cams, symmetry=symmetry)
        if found is None:
            stage["reason"] = "insufficient_gain"
            return
        _, v, meta = found
        if ground:
            v[:, 2] -= v[:, 2].min()
        m = trimesh.Trimesh(v, mesh.faces, process=False)
        if np.min(np.einsum("ij,ij->i", mesh.face_normals, m.face_normals)) < 0.5:
            stage["reason"] = "normal_flip"
            return
        if not accept(result, m, dict(meta, method="spline"), cams, axis, length):
            stage["reason"] = "projection_mismatch"
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        stage["reason"] = "unsafe_surface"
