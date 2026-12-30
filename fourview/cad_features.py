"""Extract supported CAD features from regular boundaries and dense scans."""

import csv
import io
from collections import defaultdict

import numpy as np

from .analytic import Cylinder, Plane, bins, labeling
from .brep import norm, unit


def cylinder_record(c, points):
    heights = (points - c.center) @ c.axis
    return dict(
        radius_mm=float(c.radius),
        axis=c.axis.tolist(),
        center_mm=(c.center + c.axis * ((heights.min() + heights.max()) / 2)).tolist(),
        span_mm=float(np.ptp(heights)),
        side="outer" if c.outer else "inner",
    )


def rectangular(v):
    if len(v) != 4:
        return False
    edges = np.roll(v, -1, axis=0) - v
    dirs = edges / np.maximum(norm(edges)[:, None], 1e-14)
    return bool(np.max(abs((dirs * np.roll(dirs, -1, axis=0)).sum(1))) < 0.001)


def analytic_features(xyz, shapes, out):
    # Negative wires are candidates. Confirm the material side from the
    # neighbours, then pair the two ends of one bore by its side faces.
    rims = defaultdict(list)
    cylinders = defaultdict(list)
    for i, s in shapes.items():
        if isinstance(s, Cylinder):
            cylinders[id(s)].append(i)
            continue
        for loop in out[i]:
            v = xyz[[chain[0] for chain, j in loop]]
            signed = np.cross(v - v[0], np.roll(v - v[0], -1, axis=0)).sum(0) @ s.normal
            walls = frozenset(j for chain, j in loop)
            rims[walls].append((i, signed < 0, v))
    records = []
    tags = {}

    def add(kind, walls, **details):
        label = f"{kind.upper()}_{len(records) + 1:03}"
        tags.update(dict.fromkeys(walls, label))
        records.append(dict(id=label, kind=kind, **details))

    for walls, loops in rims.items():
        mouths = [item for item in loops if item[1]]
        if not mouths:
            continue
        i, _, v = mouths[0]
        plane = shapes[i]
        # Outward bosses also have an inner wire, but their walls
        # extend in front of the plane, not behind it.
        if any(
            min(plane.gap(xyz[[q[0] for loop in out[j] for q, k in loop]])) >= -1e-6 for j in walls
        ):
            continue
        c = shapes[min(walls)]
        circle = isinstance(c, Cylinder) and not c.outer and all(shapes[j] is c for j in walls)
        rect = all(isinstance(shapes[j], Plane) for j in walls) and rectangular(v)
        dims = dict(
            profile="round" if circle else "rectangular" if rect else "polygonal",
            mouth_mm=v.mean(0).tolist(),
            direction=(-plane.normal).tolist(),
        )
        if rect:
            dims["size_mm"] = sorted([float(norm(v[1] - v[0])), float(norm(v[2] - v[1]))])
        if circle:
            dims["diameter_mm"] = float(2 * c.radius)
            dims["mouth_mm"] = (c.center - plane.normal * plane.gap(c.center)).tolist()
        kind = "opening"
        if len(loops) == 2 and loops[0][0] != loops[1][0]:
            j, inner, v2 = next(item for item in loops if item[0] != i)
            depth = -float(plane.gap(v2.mean(0)))
            opposite = plane.normal @ shapes[j].normal
            closed_sides = all(
                all(
                    neighbor in walls or neighbor in (i, j)
                    for loop in out[w]
                    for q, neighbor in loop
                )
                for w in walls
            )
            if closed_sides and depth > 1e-6:
                if inner and opposite < -0.99999:
                    kind = "through_hole"
                elif not inner and opposite > 0.99999 and len(out[j]) == 1:
                    kind = "blind_hole"
                if kind != "opening":
                    dims["depth_mm"] = depth
        add(kind, walls, **dims)

    for cells in cylinders.values():
        c = shapes[cells[0]]
        tangents = set()
        pts = []
        for i in cells:
            for loop in out[i]:
                for chain, j in loop:
                    pts.append(xyz[chain[0]])
                    s = shapes[j]
                    if (
                        isinstance(s, Plane)
                        and abs(s.normal @ c.axis) < 1e-5
                        and abs(abs(s.gap(c.center)) - c.radius) < 1e-5
                    ):
                        tangents.add(j)
        fillet = any(
            abs(shapes[i].normal @ shapes[j].normal) < 0.9999 for i in tangents for j in tangents
        )
        if any(i in tags for i in cells):
            continue
        add("fillet" if fillet else "cylinder", cells, **cylinder_record(c, np.array(pts)))
    return records, tags


def fit_circle(points, normals, axis):
    # A near-complete ring of consistently oriented normals rejects flat
    # bands, short arcs and round-looking outlines with no axial extent.
    origin = points.mean(0)
    u = unit(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]))
    frame = np.array([u, np.cross(axis, u)])
    xy = (points - origin) @ frame.T
    z = (points - origin) @ axis
    fit = np.linalg.lstsq(
        np.column_stack([2 * xy, np.ones(len(xy))]), np.sum(xy * xy, axis=1), rcond=None
    )[0]
    radial = xy - fit[:2]
    r = norm(radial)
    radius = r.mean()
    if radius <= 1e-6 or np.min(r) < 0.72 * radius or np.ptp(z) < 0.2 * radius:
        return
    angle = np.sort(np.arctan2(*radial.T))
    gap = np.max(np.diff(np.r_[angle, angle[0] + 2 * np.pi]))
    if gap > 0.52:
        return
    score = ((normals @ frame.T) * radial).sum(1) / r
    err = np.percentile(abs(r - radius), 95)
    if abs(score.mean()) < 0.982 or err > 0.12 * radius:
        return
    # Require similar radii in both axial halves, excluding tapers.
    if abs(np.mean(r[z < 0]) - np.mean(r[z >= 0])) > 0.035 * radius:
        return
    c = Cylinder(origin + fit[:2] @ frame, axis, radius, score.mean() > 0)
    return dict(
        **cylinder_record(c, points),
        radial_p95_mm=float(err),
        angular_coverage_deg=float(360 - np.degrees(gap)),
        weak=bool(err > 0.05 * radius),
    )


def approximate_cylinders(m):
    # Include intrinsic axes for objects not aligned with the world frame.
    normals = m.face_normals
    axes = np.linalg.eigh(normals.T @ (normals * m.area_faces[:, None]))[1].T
    candidates = []
    a, b = m.face_adjacency.T
    for axis in np.vstack([np.eye(3), axes]):
        if any(abs(axis @ other) > 0.99995 for other in candidates):
            continue
        candidates.append(axis)
    regions = []
    for axis in candidates:
        ok = abs(normals @ axis) < 0.07
        use = ok[a] & ok[b] & (m.face_adjacency_angles < 0.4)
        labels = labeling(len(ok), a[use], b[use])
        sizes = np.bincount(labels)
        ids = np.flatnonzero(ok & (sizes[labels] >= 24))
        for group in bins(labels[ids]):
            idx = ids[group]
            rec = fit_circle(m.triangles_center[idx], normals[idx], axis)
            if rec:
                regions.append((idx, rec))
    codes = np.zeros(len(m.faces), int)
    records = []
    for idx, rec in sorted(regions, key=lambda p: -len(p[0])):
        if np.count_nonzero(codes[idx]) > 0.3 * len(idx):
            continue
        records.append(
            dict(id=f"CYLINDER_CANDIDATE_{len(records) + 1:03}", kind="cylinder_candidate", **rec)
        )
        codes[idx] = len(records)
    return records, codes


def feature_report(records, writer):
    counts = defaultdict(int)
    for record in records:
        counts[record["kind"]] += 1
        record["step_face_ids"] = writer.named.get(record["id"], [])
    return dict(features=records, feature_counts=dict(counts))


def dense_tags(ref, vertices, triangles, quads):
    """Use the source triangles closest to the centres of emitted patches."""
    import igl

    records, codes = approximate_cylinders(ref)
    if not records:
        return [], [""] * len(triangles), [""] * len(quads)
    pts = np.vstack([vertices[triangles].mean(axis=1), vertices[quads].mean(axis=1)])
    _, nearest, _ = igl.point_mesh_squared_distance(pts, ref.vertices, ref.faces)
    labels = [""] + [r["id"] for r in records]
    tags = [labels[j] for j in codes[nearest]]
    return records, tags[: len(triangles)], tags[len(triangles) :]


def feature_csv(records):
    """One CAD feature per row. STEP references refer to this export only."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(
        [
            "id",
            "kind",
            "profile",
            "side",
            "diameter_mm",
            "radius_mm",
            "depth_mm",
            "span_mm",
            "short_side_mm",
            "long_side_mm",
            "x_mm",
            "y_mm",
            "z_mm",
            "dx",
            "dy",
            "dz",
            "radial_p95_mm",
            "angular_coverage_deg",
            "weak",
            "step_faces",
        ]
    )
    for r in records:
        writer.writerow(
            [
                r["id"],
                r["kind"],
                r.get("profile"),
                r.get("side"),
                r.get("diameter_mm"),
                r.get("radius_mm"),
                r.get("depth_mm"),
                r.get("span_mm"),
                *r.get("size_mm", ["", ""]),
                *r.get("center_mm", r.get("mouth_mm")),
                *r.get("axis", r.get("direction")),
                r.get("radial_p95_mm"),
                r.get("angular_coverage_deg"),
                r.get("weak"),
                " ".join(f"#{i}" for i in r["step_face_ids"]),
            ]
        )
    return stream.getvalue().encode("utf-8-sig")
