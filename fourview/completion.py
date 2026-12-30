"""Transfer image-supported surface changes onto occluded mirror patches."""

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.linalg import lsmr
from scipy.spatial import cKDTree

from . import feature_lines, mixed, recess, refine
from .diagnostics import reproject
from .mesh import stl_check
from .native import rasterize


def reflection(mesh):
    """Test reflections through three principal midplanes in the calibrated frame."""
    xyz, fi = trimesh.sample.sample_surface(mesh, 16000, seed=7)
    normal = mesh.face_normals[fi]
    size = mesh.extents.max()
    ctr = mesh.bounds.mean(0)
    tree = cKDTree(xyz)
    scores = []
    for axis in range(3):
        signs = np.ones(3)
        signs[axis] = -1
        q = (xyz - ctr) * signs + ctr
        dist, near = tree.query(q)
        gap = abs(np.sum((xyz[near] - q) * normal[near], axis=1))
        cos = np.sum(normal[near] * (normal * signs), axis=1)
        scores.append(
            float(
                np.mean(np.exp(-gap / (0.003 * size)) * np.clip(cos, 0, 1) * (dist < 0.04 * size))
            )
        )
    axis = int(np.argmax(scores))
    if scores[axis] < 0.82 or scores[axis] - sorted(scores)[1] < 0.08:
        axis = None
    return axis, scores


class Local(mixed.Lattice):
    def lock(self, p):
        distance = (self.center - self.lower) - np.abs(p - self.center)
        return np.tanh(np.maximum(0, distance) / (0.4 * self.step))

    def jac(self, p, d):
        return super().jac(p, d * self.lock(p))

    def displacement(self, p, state):
        return super().displacement(p, state) * self.lock(p)


def solve(mesh, views, cams, observations, axis):
    scale = max(mesh.extents)
    grid = Local(mesh, axis, resolution=18)
    planes = mixed.plane_rows(grid, mixed.planar_regions(mesh))
    matrices = [planes]
    targets = [np.zeros(planes.shape[0])]
    for lines in observations:
        c = cams[lines.view]
        # Balance the evidence by view, reducing the influence of isolated edges.
        precision = lines.weights / max(lines.weights.sum(), max(views[lines.view][1].shape) * 0.08)
        w = np.sqrt(precision * 650) / c.m
        matrices.append(grid.jac(lines.points(mesh.vertices), lines.gradient * w[:, None]))
        targets.append(w * lines.residual)

    edges = mesh.face_adjacency_edges, mesh.face_adjacency
    for c, (_, mask) in zip(cams, views, strict=True):
        o = refine.Observation(mask)
        row = o.constraint(mesh, c, mesh.vertices, edges)
        if row is None:
            return
        _, e, weight, _, d, xyz = row
        tol = max(0.85, o.span * 0.005)
        w = np.sqrt(weight * 6000 / max(1, weight.sum()) / (1 + (e / tol) ** 2)) / c.m
        matrices.append(grid.jac(xyz, d * w[:, None]))
        targets.append(-w * e * 0.42)
    A = sparse.vstack(matrices, format="csr")
    b = np.concatenate(targets)
    state = lsmr(A, b, damp=1.35, maxiter=42, atol=1.0e-6, btol=1.0e-6)[0]
    nodes = state.reshape(*grid.shape, 3)
    largest = np.linalg.norm(
        [np.max(np.linalg.norm(np.diff(nodes, axis=i), axis=-1)) for i in range(3)]
    )
    state /= max(
        1, largest / (0.55 * grid.step), np.linalg.norm(nodes, axis=-1).max() / (0.27 * grid.step)
    )
    delta = grid.displacement(mesh.vertices, state)
    return delta / max(1.0, np.linalg.norm(delta, axis=1).max() / (0.014 * scale))


def alignment(mesh, cams, views, lines):
    errs = []
    weights = []
    for line in lines:
        j = line.view
        uv, _ = cams[j].apply(line.points(mesh.vertices))
        uv += (np.array(views[j][1].shape[::-1]) - 1) * 0.5
        residual = np.sum((uv - line.source) * line.normal, axis=1) - line.residual
        errs.append(np.average(abs(residual), weights=line.weights))
        weights.append(line.weights.sum() ** 0.5)
    return float(np.average(errs, weights=weights))


def hidden_support(mesh, cams, views, lines, axis):
    """Estimate which reflected samples really are out of sight, using depth tests."""
    if axis is None:
        return 0
    p = np.vstack([line.points(mesh.vertices) for line in lines])
    p[:, axis] = mesh.bounds[:, axis].sum() - p[:, axis]
    seen = np.zeros(len(p), bool)
    for c, (_, mask) in zip(cams, views, strict=True):
        uv, z = c.apply(mesh.vertices)
        origin = (np.array(mask.shape[::-1]) - 1) * 0.5
        depth, face = rasterize(mesh, uv + origin, mask.shape, z)
        coords, d = c.apply(p)
        x, y = np.rint(coords + origin).astype(int).T
        idx = np.flatnonzero((x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0]))
        a, b = y[idx], x[idx]
        seen[idx] |= (face[a, b] >= 0) & (abs(depth[a, b] - d[idx]) < 2.0)
    return int((~seen).sum())


def commit(result, mesh, *, tolerance=0.10):
    """Check a copy, including the actual exported STL and all input masks."""
    from .result import Result

    if mesh is None:
        return False
    binary, test = stl_check(mesh)
    if test.euler_number != result.mesh.euler_number or not np.allclose(
        test.extents, result.mesh.extents, atol=0.001
    ):
        return False
    report = result.report
    trial = Result(mesh, dict(pose=report["pose"]), result.views)
    scores = reproject(trial)
    diff = np.subtract(scores, report["mask_iou_pct"])
    if diff.min() < -tolerance or diff.mean() < -0.02:
        return False
    result.mesh = mesh
    result.files.update({k: v for k, v in trial.files.items() if k.startswith("check/")})
    result.files["model.stl"] = binary
    report.update(size_mm=test.extents.tolist(), triangles=len(mesh.faces), mask_iou_pct=scores)
    if "mask_iou" in report:
        report["mask_iou"] = [score * 0.01 for score in scores]
    return True


def fit(result, *, hint=None, transfer=True):
    r = result.report
    info = r["features"] = dict(applied=False)
    edge = r.get("edges", {})
    if edge.get("applied"):
        paired = edge.get("paired_rims", 0)
        evidence = edge.get("measured_profiles", [])
        info.update(applied=bool(paired or evidence), paired_rims=paired, method="sections")
        if evidence:
            info["measured_profiles"] = evidence
        return
    if (
        r.get("shape") in ("plate", "vessel", "lathe")
        or r.get("mixed", {}).get("method") == "rounded_body"
    ):
        info.update(reason="protected_profile")
        return
    if min(r["mask_iou_pct"]) < 80:
        info.update(reason="low_overlap")
        return
    mesh = result.mesh
    views = result.views
    cams = refine.cameras(r, views)
    axis, scores = reflection(mesh)
    if not transfer:
        axis = None
    info.update(
        axis=None if axis is None else "xyz"[axis],
        symmetry=scores,
        before_mask_iou_pct=r["mask_iou_pct"],
    )
    lines = []
    for j, (c, v) in enumerate(zip(cams, views, strict=True)):
        obs = feature_lines.observe(mesh, c, v, j)
        if obs is not None and len(obs.alpha) >= 12 and obs.weights.sum() > 3:
            lines.append(obs)
    info["support"] = [dict(view=line.view + 1, samples=len(line.alpha)) for line in lines]
    if len(lines) >= 2:
        info["occluded_mirror_samples"] = hidden_support(mesh, cams, views, lines, axis)
        start = alignment(mesh, cams, views, lines)
        info["before_px"] = start
        delta = solve(mesh, views, cams, lines, axis)
        if delta is not None:
            # Near the pixel sampling limit even a coherent line can move
            # with blur or quantisation. Dampen the update in this regime.
            step = min(1.0, start / 2)
            for fraction in (step, step * 0.5, step * 0.25):
                candidate = trimesh.Trimesh(
                    mesh.vertices + fraction * delta, mesh.faces, process=False
                )
                score = alignment(candidate, cams, views, lines)
                if score >= 0.98 * start:
                    continue
                if np.min(np.einsum("ij,ij->i", mesh.face_normals, candidate.face_normals)) < 0.65:
                    continue
                try:
                    if commit(result, candidate):
                        info.update(
                            applied=True,
                            method="lines",
                            after_px=score,
                            max_shift_mm=float(fraction * np.linalg.norm(delta, axis=1).max()),
                        )
                        for line in lines:
                            i = line.view
                            result.files[f"features/{i}.jpg"] = feature_lines.overlay(
                                line, candidate, cams[i], views[i]
                            )
                        break
                except ValueError:
                    continue
    if hint is not None:
        view, center, half, basis, limit = hint
        try:
            evidence = recess.depth_from_edges(
                cams[view], views[view][0], center, half, basis, limit
            )
            if evidence is not None:
                proposed = recess.cut(result.mesh, center, half, basis, evidence["depth_mm"])
                if commit(result, proposed):
                    info.update(applied=True, recess=evidence)
                    r.setdefault("warnings", []).append(
                        "くぼみは壁と底の境界から推定しました。実測寸法ではありません。"
                    )
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            info["recess_skipped"] = True
    if not info["applied"]:
        info["reason"] = "insufficient_support"
