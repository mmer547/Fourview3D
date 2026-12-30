"""Feature-driven deformation of shared control points, preserving planar regions."""

import manifold3d
import numpy as np

from .brep import norm, unit
from .cad_patches import patch_key
from .freeform import encode_smooth


def arrays(g):
    # Do not change the rest shape when rebuilding successive edits.
    data = {key: np.array(g[key], dtype=float) for key in ("vertices", "mid", "center")}
    data.update(
        {
            key: np.array(g[key], dtype=np.int64)
            for key in ("triangles", "quads", "edges", "ids", "retries")
        }
    )
    # JSON represents all empty matrices as []. Restore their column counts.
    for key, width in [
        ("mid", 3),
        ("center", 3),
        ("triangles", 3),
        ("quads", 4),
        ("edges", 2),
        ("ids", 4),
    ]:
        if not data[key].size:
            data[key] = data[key].reshape(0, width)
    for key in ["tri_tags", "quad_tags"]:
        data[key] = g[key]
    data["records"] = [r.copy() for r in g["records"]]
    data["groups"] = [
        (np.array(p, dtype=float), np.array(n, dtype=float), loops) for p, n, loops in g["groups"]
    ]
    return data


def deformation(points, commands):
    """A compact, smooth radial cage moves adjoining surfaces across small gaps too."""
    delta = np.zeros_like(points)
    for center, axis, radius, span, gain, shift in commands:
        local = points - center
        axial = local @ axis
        radial = local - np.outer(axial, axis)

        # Full gain across the reference rim. Smoothly taper away from its caps
        # and surrounding ring. All displacements use the undeformed frame.
        def taper(t):
            t = np.clip(t, 0, 1)
            return 1 - t * t * (3 - 2 * t)

        weight = taper((norm(radial) / radius - 1.18) / 1.55) * taper(
            ((abs(axial) - span * 0.5) / radius - 0.16) / 1.32
        )
        delta += (gain * radial + shift) * weight[:, None]
    return points + delta


def replane(d, original):
    # A nonlinear deformation can bend a polygon. Restore its triangulation
    # where a single plane would no longer contain all the shared vertices.
    v = d["vertices"]
    keep = []
    triangles = [d["triangles"]]
    for p, n, loops in d["groups"]:
        ids = np.concatenate(loops)
        points = v[ids]
        if np.array_equal(points, original[ids]):
            keep.append((p, n, loops))
            continue
        origin = points.mean(0)
        normal = np.linalg.svd(points - origin, full_matrices=False)[2][-1]
        if np.max(abs((points - origin) @ normal)) < 1e-8:
            keep.append((origin, normal if n @ normal > 0 else -normal, loops))
            continue
        u = unit(np.cross(n, np.eye(3)[np.argmin(abs(n))]))
        frame = np.stack([u, np.cross(n, u)])
        tris = manifold3d.triangulate([(original[row] - p) @ frame.T for row in loops])
        if not len(tris):
            raise ValueError("平面を分割できません。")
        triangles.append(ids[tris])
    d["groups"] = keep
    d["triangles"] = np.vstack(triangles)
    d["tri_tags"] = d["tri_tags"] + [""] * (len(d["triangles"]) - len(d["tri_tags"]))


def pairs(records):
    """Pair nearby parallel cylinder axes when their axial intervals overlap."""
    used = set()
    matches = []
    for i, a in enumerate(records):
        axis = np.asarray(a["axis"])
        for j, b in enumerate(records[i + 1 :], i + 1):
            if abs(axis @ b["axis"]) < 0.999:
                continue
            delta = np.asarray(b["center_mm"]) - np.asarray(a["center_mm"])
            if abs(delta @ axis) > 0.5 * min(a["span_mm"], b["span_mm"]):
                continue
            vector = delta - axis * (delta @ axis)
            spacing = norm(vector)
            if spacing > 1.3 * (a["radius_mm"] + b["radius_mm"]):
                matches.append((spacing, i, j, vector))
    for spacing, i, j, vector in sorted(matches):
        if i in used or j in used:
            continue
        used.update([i, j])
        yield f"AXES_{i + 1:03}_{j + 1:03}.pitch", float(spacing), i, j, vector / spacing


def dimensions(geometry):
    records = geometry["records"]
    out = {r["id"] + ".diameter": 2 * r["radius_mm"] for r in records}
    for key, value, *_ in pairs(records):
        out[key] = value
    return out


def spline_model(geometry, values, original, rejected=None):
    d = arrays(geometry)
    commands = []
    shifts = np.zeros((len(d["records"]), 3))
    for name, spacing, i, j, direction in pairs(d["records"]):
        delta = 0.5 * (values.get(name, spacing) - spacing) * direction
        shifts[i] -= delta
        shifts[j] += delta
    for r, shift in zip(d["records"], shifts, strict=True):
        key = r["id"] + ".diameter"
        gain = values.get(key, original[key]) / original[key] - 1
        if gain or np.any(shift):
            commands.append(
                (
                    np.array(r["center_mm"]),
                    np.array(r["axis"]),
                    r["radius_mm"],
                    r["span_mm"],
                    gain,
                    shift,
                )
            )
        # These remain design targets, not measurements of roundness after deformation.
        if values != original:
            r["center_mm"] = ((np.asarray(r["center_mm"]) + shift) * values["model.scale"]).tolist()
            r["radius_mm"] = values[key] * values["model.scale"] / 2
            r["span_mm"] *= values["model.scale"]
            r["source_radial_p95_mm"] = r.pop("radial_p95_mm", None)
    if commands:
        v = d["vertices"]
        new = deformation(v, commands)
        for key, idx in [("mid", "edges"), ("center", "quads")]:
            cells = d[idx]
            moved = deformation(v[cells].mean(1) + d[key], commands) - new[cells].mean(1)
            if key == "mid":
                # Straight trim edges (including every plane/spline boundary) stay straight.
                moved[~np.any(d[key], axis=1)] = 0
            d[key] = moved
        d["vertices"] = new
        replane(d, v)
    scale = values.get("model.scale", 1.0)
    if scale != 1:
        for p, _n, _loops in d["groups"]:
            p *= scale
        for key in ["vertices", "mid", "center"]:
            d[key] *= scale
    if rejected:
        d["retries"] += np.array(
            [rejected[patch_key(d["vertices"][row])] for row in d["quads"]], dtype=int
        )
    return encode_smooth(**d)
