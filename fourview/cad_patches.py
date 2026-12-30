"""Refit surface samples jointly, then join compatible biquadratic spans."""

import numpy as np

from .brep import norm, unit


def basis():
    """Sample each biquadratic over its interior. Unknowns are vertex positions,
    the four edge-midpoint offsets and the offset from the bilinear centre."""
    u, v = np.meshgrid([0.08, 0.28, 0.5, 0.72, 0.92], [0.08, 0.28, 0.5, 0.72, 0.92])
    u, v = u.ravel(), v.ravel()
    x, y = 4 * u * (1 - u), 4 * v * (1 - v)
    return np.column_stack(
        [
            (1 - u) * (1 - v),
            u * (1 - v),
            u * v,
            (1 - u) * v,
            x * (1 - v - y / 2),
            y * (u - x / 2),
            x * (v - y / 2),
            y * (1 - u - x / 2),
            x * y,
        ]
    )


def matrix(cells, weights, count):
    from scipy.sparse import csr_matrix

    n = len(cells) * len(weights)
    j = np.broadcast_to(cells[:, None, :], (len(cells), *weights.shape))
    w = np.broadcast_to(weights, j.shape)
    return csr_matrix((w.ravel(), j.ravel(), np.arange(n + 1) * cells.shape[1]), shape=(n, count))


def refine(m, ref, tol, hold, t, q, mid, center, e, ids):
    import igl
    from scipy.sparse import diags, vstack
    from scipy.sparse.linalg import spsolve

    v = m.vertices
    # Refit shared vertices and poles at once. Prevent movement of seams on planes or tight folds.
    h = 2 * m.area_faces / norm(np.diff(m.triangles[:, [0, 1, 2, 0]], axis=1)).max(1)
    reach = np.full(len(v), np.inf)
    np.minimum.at(reach, m.faces.ravel(), np.repeat(h * 0.075, 3))
    # Keep the control net inside the neighbourhood of each fit.
    span = reach.copy()
    reach[m.faces[hold].ravel()] = 0
    reach[m.face_adjacency_edges[m.face_adjacency_angles > 1.05].ravel()] = 0
    dim = norm(v[e[:, 0]] - v[e[:, 1]])
    limits = np.r_[
        np.minimum(reach, tol * 0.56),
        np.where(np.bincount(ids.ravel()) == 2, np.minimum(dim * 0.07, tol * 0.75), 0),
        np.minimum(tol, dim[ids].min(1) * 0.07),
    ]
    ilen = slice(len(v), len(v) + len(e))
    sharp = m.face_adjacency_edges[m.face_adjacency_angles > 0.36]
    codes = sharp[:, 0] * len(v) + sharp[:, 1]
    sharp_edge = np.isin(e[:, 0] * len(v) + e[:, 1], codes)
    limits[ilen] = np.minimum(limits[ilen], span[e].min(1) * 0.7)
    limits[ilen][sharp_edge] = 0
    limits[-len(q) :] = np.minimum(limits[-len(q) :], span[q].min(1) * 1.45)
    mid = mid.copy()
    mid[sharp_edge] = 0
    x = np.vstack([v, mid, center])
    qids = np.column_stack([q, ids + len(v), np.arange(len(q)) + len(v) + len(e)])
    grid = basis()
    bary = np.array(
        [
            [0.6, 0.2, 0.2],
            [0.2, 0.6, 0.2],
            [0.2, 0.2, 0.6],
            [0.82, 0.09, 0.09],
            [0.09, 0.82, 0.09],
            [0.09, 0.09, 0.82],
            [1 / 3] * 3,
        ]
    )
    a = vstack([matrix(qids, grid, len(x)), matrix(t, bary, len(x))], format="csr")
    pts = a @ x
    _, _, near = igl.point_mesh_squared_distance(pts, ref.vertices, ref.faces)
    areas = norm(np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]])) * 0.5
    tri = norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])) * 0.5
    weight = np.r_[np.repeat(areas / len(grid), len(grid)), np.repeat(tri / len(bary), len(bary))]
    weight *= np.minimum(1, tol / np.maximum(norm(near - pts), 1e-10))
    b = a.T @ diags(weight)
    lhs = b @ a
    lhs += diags(0.055 * lhs.diagonal() + 1e-10)
    rhs = b @ (near - pts)
    active = limits > 0
    off = np.vstack([np.zeros_like(v), mid, center])
    dx = np.zeros_like(x)
    for _ in range(2):
        if not active.any():
            break
        d = spsolve(lhs[active][:, active], (rhs - lhs @ dx)[active]).reshape(-1, 3)
        step = off[active] + dx[active] + d
        ratios = limits[active] / np.maximum(1e-14, norm(step))
        dx[active] = step * np.minimum(1, ratios)[:, None] - off[active]
        if not np.isfinite(step).all():
            raise ValueError("singular patch fit")
        if ratios.min() >= 1:
            break
        active[active] = ratios >= 1
    out = x + dx
    out[len(v) :][limits[len(v) :] == 0] = 0
    shift = out[ilen]
    shift[norm(shift) < tol * 0.012] = 0
    return np.split(out, [len(v), len(v) + len(e)])


def edge_normals(p):
    # Outward normals along the start of each U span.
    r = np.array([0, 0.5, 1])
    b = np.stack([(1 - r) ** 2, 2 * r * (1 - r), r * r], axis=1)
    d = np.stack([r - 1, 1 - 2 * r, r], axis=1)
    n = np.cross(b @ (p[:, 1] - p[:, 0]), d @ p[:, 0])
    return n / np.maximum(norm(n)[:, :, None], 1e-14)


def strips(q, ids, grids, tags):
    directed = {}
    normals = []
    directions = []
    for i in range(4):
        # rotate by i quarter turns to put edge i on the left (-U)
        row = np.rot90(grids, -(i + 1) % 4, axes=(1, 2))
        tangent = row[:, 2, ::2] - row[:, 0, ::2]
        directions.append(tangent / np.maximum(norm(tangent)[:, :, None], 1e-12))
        normals.append(edge_normals(row))
        for k, j in enumerate(ids[:, i]):
            directed.setdefault(j, []).append((k, i))
    adj = {}
    scores = []
    for cells in directed.values():
        if len(cells) != 2:
            continue
        (a, i), (b, j) = cells
        if tags[a] != tags[b]:
            continue
        dot = np.min(np.sum(normals[i][a] * normals[j][b, ::-1], axis=1))
        forward = -np.sum(directions[i][a] * directions[j][b, ::-1], axis=1)
        if dot < 0.986 or forward.min() < 0.56:
            continue
        adj[a, i] = b, j
        adj[b, j] = a, i
        scores.append((-dot, a, i))
    used = set()

    def extend(a, i, vertices):
        seq = []
        while (a, i) in adj and len(seq) < 3:
            a, j = adj[a, i]
            if a in used or any(q[a, (j + k) % 4] in vertices for k in (2, 3)):
                break
            vertices.update(q[a])
            used.add(a)
            seq.append((a, (j + 1) % 4))
            i = (j + 2) % 4
        return seq

    for _, a, i in sorted(scores):
        if a in used or adj[a, i][0] in used:
            continue
        used.add(a)
        vertices = set(q[a])
        right = extend(a, i, vertices)
        left = extend(a, (i + 2) % 4, vertices)
        yield [(c, (r + 2) % 4) for c, r in reversed(left)] + [(a, (i - 1) % 4)] + right
    for a in range(len(q)):
        if a not in used:
            yield [(a, 0)]


def patch_key(points):
    # Match spans after STEP import regardless of face order and parameter orientation.
    return tuple(sorted(tuple(round(float(x), 6) for x in row) for row in points))


def emit(w, v, q, ids, grids, mid, tags, retries):
    stat = {}

    def accepted():
        for strip in strips(q, ids, grids, tags):
            if any(retries[c] for c, r in strip):
                for cell in strip:
                    yield [cell]
            else:
                yield strip

    for strip in accepted():
        first = strip[0][0]
        if retries[first] > 1:
            # A twisted bilinear span can still produce inverted facets.
            # Restore the original, consistently oriented triangle diagonal.
            a, b, c, d = q[first]
            for i, j, k in [(a, b, c), (a, c, d)]:
                loop = [w.edge(i, j), w.edge(j, k), w.edge(k, i)]
                w.face(
                    [loop], w.plane(v[i], unit(np.cross(v[j] - v[i], v[k] - v[i]))), tag=tags[first]
                )
            continue
        count = len(strip)
        stat[count] = stat.get(count, 0) + 1
        parts = [np.rot90(grids[c], -r) for c, r in strip]
        net = np.concatenate([parts[0]] + [p[1:] for p in parts[1:]])
        vertices = [(np.roll(q[c], -r), np.roll(ids[c], -r)) for c, r in strip]

        def edge(k, i, vertices=vertices):
            row, current = vertices[k]
            a, b, j = row[i], row[(i + 1) % 4], current[i]
            curve = None
            if (min(a, b), max(a, b)) not in w.edges and mid[j].any():
                curve = w.spline(np.array([v[a], (v[a] + v[b]) * 0.5 + 2 * mid[j], v[b]]))
            return w.edge(a, b, curve)

        loop = (
            [edge(k, 0) for k in range(count)]
            + [edge(-1, 1)]
            + [edge(k, 2) for k in reversed(range(count))]
            + [edge(0, 3)]
        )
        w.face([loop], w.surface(net), tag=tags[strip[0][0]])
    return stat
