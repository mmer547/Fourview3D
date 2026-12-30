"""Infer planes, circular cylinders and their shared trim curves."""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import make_interp_spline
from scipy.optimize import least_squares

from .brep import Writer, norm, unit


def labeling(n, a, b):
    graph = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return sp.csgraph.connected_components(graph, directed=False)[1]


def bins(ids):
    order = np.argsort(ids, kind="stable")
    for a in np.split(order, np.flatnonzero(np.diff(ids[order])) + 1):
        if len(a):
            yield a


@dataclass
class Plane:
    center: np.ndarray
    normal: np.ndarray

    def gap(self, p):
        return (p - self.center) @ self.normal


@dataclass
class Cylinder:
    center: np.ndarray
    axis: np.ndarray
    radius: float
    outer: bool

    def gap(self, p):
        x = p - self.center
        u = x @ self.axis
        return norm(x - np.expand_dims(u, -1) * self.axis) - self.radius


def detect(m):
    """Identify planar regions and equally spaced bands of generator lines.

    A cylinder has neighbouring planes with parallel intersection directions
    and equal dihedral angles. The common edges project to samples on a circle.
    Check both the radius residual and the offsets of the supporting planes.
    """
    a, b = m.face_adjacency.T
    n = m.face_normals
    dots = np.sum(n[a] * n[b], axis=1)
    flat = dots > np.cos(0.002)
    region = labeling(len(n), a[flat], b[flat])
    planes = {}
    for ids in bins(region):
        i = region[ids[0]]
        k = ids[np.argmax(m.area_faces[ids])]
        plane = Plane(m.triangles_center[k], n[k])
        if max(abs(plane.gap(m.triangles[ids].reshape(-1, 3)))) > 1e-5:
            raise ValueError("plane drift")
        planes[i] = plane
    axes = np.cross(n[a], n[b])
    theta = m.face_adjacency_angles
    sel = np.flatnonzero((theta > 0.012) & (theta < 0.42))
    d = axes[sel]
    d *= np.sign(d[np.arange(len(d)), abs(d).argmax(1)])[:, None]
    d /= norm(d)[:, None]
    key = np.round(np.column_stack([d, theta[sel]]), 3)
    _, lab = np.unique(key, axis=0, return_inverse=True)
    labels = np.arange(len(planes))
    taken = set()
    for ix in bins(lab):
        if len(ix) < 3:
            continue
        use = sel[ix]
        j = labeling(len(planes), region[a[use]], region[b[use]])
        for p in bins(j[region[a[use]]]):
            sub = use[p]
            if len(sub) < 3:
                continue
            ids = np.unique(region[m.face_adjacency[sub]])
            if len(ids) < 4 or set(ids) & taken:
                continue
            axis = unit(np.mean(d[ix[p]], 0))
            u = unit(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]))
            frame = np.array([u, np.cross(axis, u)])
            xyz = m.vertices[np.unique(m.face_adjacency_edges[sub])]
            origin = xyz.mean(0)
            xy = (xyz - origin) @ frame.T
            coef = np.linalg.lstsq(
                np.column_stack([2 * xy, np.ones(len(xy))]), (xy * xy).sum(1), rcond=None
            )[0]
            center = origin + coef[:2] @ frame
            radial = xy - coef[:2]
            radius = norm(radial).mean()
            if np.ptp(norm(radial)) > 2e-5 or radius < 0.01:
                continue
            delta = np.median(theta[sub])
            dist = np.array([planes[k].gap(center) for k in ids])
            if np.max(np.abs(abs(dist) - radius * np.cos(delta / 2))) > 1e-4:
                continue
            cyl = Cylinder(center, axis, radius, bool(dist.mean() < 0))
            # split broad arcs at common straight generators
            vnorm = np.array([planes[k].normal for k in ids])
            arg = np.arctan2(*(vnorm @ frame.T)[:, ::-1].T)
            if np.linalg.norm(vnorm.mean(0)) < 0.75:
                chunks = np.floor((arg + np.pi) / (np.pi / 2)).astype(int) % 4
                for group in bins(chunks):
                    h = ids[group]
                    labels[h] = h[0]
                    planes[h[0]] = cyl
            else:
                labels[ids] = ids[0]
                planes[ids[0]] = cyl
            taken.update(ids)
    mlabels = labels[region]
    return mlabels, {k: planes[k] for k in np.unique(mlabels)}


def topology(m, labels):
    # Build one shared chain per region boundary
    edges = {}
    for triangle, label in zip(m.faces.tolist(), labels.tolist(), strict=True):
        for v, w in zip(triangle, triangle[1:] + triangle[:1], strict=True):
            edges[v, w] = label
    paths = {}
    corners = {}
    for (v, w), i in edges.items():
        j = edges[w, v]
        if i == j:
            continue
        corners.setdefault(v, set()).update((i, j))
        chain = paths.setdefault(i, {})
        if v in chain:
            raise ValueError("non-simple boundary")
        chain[v] = (w, j)
    nodes = {v: lst for v, lst in corners.items() if len(lst) >= 3}
    outlines = {}
    for i, path in paths.items():
        loops = []
        while path:
            a = next((v for v in path if v in nodes), None)
            if a is None:
                raise ValueError("closed without a vertex")
            loop = []
            v = a
            while True:
                q = [v]
                while True:
                    if v not in path:
                        raise ValueError("incomplete patch boundary")
                    v, j = path.pop(v)
                    q.append(v)
                    if v in nodes:
                        break
                if q[0] == q[-1]:
                    raise ValueError("closed edge")
                loop.append((q, j))
                if v == a:
                    break
            loops.append(loop)
        outlines[i] = loops
    return nodes, outlines


def snap(shapes, out):
    # STL rounding and polygon offsets can separate a nominally tangent plane
    # from the fitted cylinder. Constrain the line of contact at both ends.
    tangents = {}
    for i, c in shapes.items():
        if not isinstance(c, Cylinder):
            continue
        for loop in out[i]:
            for chain, j in loop:
                b = shapes[j]
                if not isinstance(b, Plane) or abs(c.axis @ b.normal) > 1e-5:
                    continue
                d = b.gap(c.center)
                gap = abs(d) - c.radius
                if abs(gap) > min(0.002, 0.0004 * c.radius):
                    continue
                c.center = c.center - np.sign(d) * gap * b.normal
                for v in [chain[0], chain[-1]]:
                    tangents.setdefault(v, []).append((c, np.cross(c.axis, b.normal)))
    return tangents


def corners(m, shapes, nodes, out, *, travel=0.025):
    tangents = snap(shapes, out)
    v = m.vertices.copy()
    for i, nb in nodes.items():
        p = v[i]

        def residual(q, nb=nb, i=i, p=p):
            return np.r_[
                [shapes[j].gap(q) for j in nb],
                [(q - c.center) @ k for c, k in tangents.get(i, [])],
                (q - p) * 1.0e-5,
            ]

        if np.max(abs(residual(p))) < 1.0e-9:
            continue
        q = least_squares(residual, p, gtol=1.0e-12).x
        if norm(q - p) > travel or max(abs(residual(q)[:-3])) > 3.0e-6:
            raise ValueError("corner")
        v[i] = q
    return v


def radial(c, v):
    d = v - c.center
    return d - np.expand_dims(d @ c.axis, -1) * c.axis


def intersection(w, c, b, points):
    a, z = points[[0, -1]]
    if isinstance(c, Plane):
        c, b = b, c
    if isinstance(c, Plane):
        return None
    if isinstance(b, Plane):
        dot = abs(b.normal @ c.axis)
        if dot < 1.0e-5:
            return None
        if dot < 1 - 1e-9:
            raise ValueError("oblique")
        center = c.center + c.axis * ((a - c.center) @ c.axis)
        x = a - center
        y = z - center
        return w.circle(center, unit(np.cross(x, y)), c.radius, x)
    if abs(b.axis @ c.axis) > 0.999999:
        return None
    # Trace the intersection by shooting generators from the smaller
    # cylinder. Fit one common spline for both trims, with fixed ends.
    if c.radius > b.radius:
        c, b = b, c
    u = unit(radial(c, a))
    v = np.cross(c.axis, u)
    f = radial(c, z)
    angle = np.arctan2(f @ v, f @ u)
    t = np.linspace(0, 1, 49)
    cs = (angle * t)[:, None]
    pts = c.center + c.radius * (np.cos(cs) * u + np.sin(cs) * v)
    r = radial(b, pts)
    d = c.axis - b.axis * (c.axis @ b.axis)
    A = d @ d
    B = r @ d
    disc = B**2 - A * ((r * r).sum(1) - b.radius**2)
    if disc.min() < -1e-5:
        raise ValueError("crossing")
    sign = np.sign(np.mean(radial(b, points) @ d))
    pts += ((-B + sign * np.sqrt(disc.clip(min=0))) / A)[:, None] * c.axis
    if max(norm(pts[[0, -1]] - points[[0, -1]])) > 0.001:
        raise ValueError("branch")
    pts[0], pts[-1] = a, z
    spl = make_interp_spline(t, pts)
    test = spl((t[1:] + t[:-1]) * 0.5)
    if max(np.max(abs(c.gap(test))), np.max(abs(b.gap(test)))) > 1e-5:
        raise ValueError("intersection residual")
    return w.spline(spl.c, spl.t)


def build_analytic(m):
    labels, shapes = detect(m)
    if len(shapes) > 0.65 * len(m.faces) or len(shapes) > 2200:
        raise ValueError("Insufficient regular surfaces")
    nodes, out = topology(m, labels)
    xyz = corners(m, shapes, nodes, out)
    from .cad_features import analytic_features

    features, tags = analytic_features(xyz, shapes, out)
    return encode_analytic(xyz, shapes, out, features, tags)


def encode_analytic(xyz, shapes, out, features, tags):
    from .cad_features import feature_report

    w = Writer(xyz)
    for i, loops in out.items():
        s = shapes[i]
        if isinstance(s, Plane):
            surface = w.plane(s.center, s.normal)

            def area(loop, s=s):
                p = xyz[[v for q, j in loop for v in q[:-1]]]
                return np.cross(p, np.roll(p, -1, axis=0)).sum(0) @ s.normal

            loops.sort(key=area, reverse=True)
            pos = True
        else:
            p = xyz[[v for q, j in loops[0] for v in q]]
            surface = w.cylinder(s, -unit(radial(s, p).mean(0)))
            pos = s.outer
        paths = []
        for loop in loops:
            path = []
            for q, j in loop:
                a, b = q[0], q[-1]
                key = min(a, b), max(a, b)
                curve = None
                if key not in w.edges:
                    curve = intersection(w, s, shapes[j], xyz[q])
                path.append(w.edge(a, b, curve))
            paths.append(path)
        w.face(paths, surface, pos, tag=tags.get(i, ""))
    return w.finish(), feature_report(features, w)
