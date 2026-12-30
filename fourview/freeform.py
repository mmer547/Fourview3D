"""Fit planar patches and biquadratic splines, preserving creases."""

import numpy as np
import trimesh

from .analytic import bins, labeling
from .brep import Writer, norm, unit
from .cad_features import dense_tags, feature_report
from .cad_patches import emit, patch_key, refine
from .mesh import verify
from .step import boundary


def flats(m, tol):
    # Fit nearly planar connected regions, largest first, without relocating shared seams twice.
    n = m.face_normals
    a, b = m.face_adjacency.T
    v = m.vertices.copy()
    locked = np.zeros(len(v), bool)
    # Clamp the one-ring of any tight fold before fitting planes or splines.
    creases = m.face_adjacency_edges[m.face_adjacency_angles > 1.75]
    locked[creases.ravel()] = True
    fixed = locked[m.faces].any(axis=1)
    locked[m.faces[fixed].ravel()] = True
    groups = []
    taken = np.zeros(len(n), bool)
    clearance = np.full(len(v), np.inf)
    heights = 2 * m.area_faces / norm(np.diff(m.triangles[:, [0, 1, 2, 0]], axis=1)).max(1)
    np.minimum.at(clearance, m.faces.ravel(), np.repeat(heights, 3))
    for angle in [0.031, 0.009, 0.0005]:
        use = (m.face_adjacency_angles < angle) & ~taken[a] & ~taken[b]
        lab = labeling(len(n), a[use], b[use])
        ix = np.flatnonzero((np.bincount(lab)[lab] > 1) & ~taken)
        patches = [ix[r] for r in bins(lab[ix])]
        for patch in sorted(patches, key=lambda f: -np.sum(m.area_faces[f])):
            idx = np.unique(m.faces[patch])
            if locked[idx].any():
                continue
            xyz = v[idx]
            origin = xyz.mean(0)
            axes = np.linalg.svd(xyz - origin, full_matrices=False)[2]
            normal = axes[-1] * np.sign(axes[-1] @ n[patch[0]])
            change = (xyz - origin) @ normal
            if np.any(abs(change) > np.minimum(clearance[idx] * 0.07, tol * 0.09)):
                continue
            if np.min(n[patch] @ normal) < 0.999:
                continue
            loops = boundary(m.faces[patch], v, normal)
            if not loops:
                continue
            v[idx] -= normal * change[:, None]
            locked[idx] = True
            taken[patch] = True
            groups.append((origin, normal, loops))
    return trimesh.Trimesh(v, m.faces, process=False), taken, groups, fixed


def quads(m, tol, mask):
    faces = m.faces
    a, b = m.face_adjacency.T
    i, j = m.face_adjacency_edges.T
    k = faces[a].sum(1) - i - j
    h = faces[b].sum(1) - i - j
    quad = np.column_stack([i, k, j, h])
    # Order each quadrilateral consistently with the triangles.
    direction = np.any(
        (faces[a] == i[:, None]) & (np.roll(faces[a], -1, axis=1) == j[:, None]), axis=1
    )
    quad[direction] = quad[direction][:, [2, 1, 0, 3]]
    v = m.vertices[quad]
    edges = np.roll(v, -1, axis=1) - v
    area = np.cross(edges, np.roll(edges, -1, axis=1))
    normal = m.face_normals[a] + m.face_normals[b]
    proj = (area * normal[:, None, :]).sum(2) / 2
    # Reject reflex corners, slivers and pairs straddling a sharp edge.
    ratio = proj / (norm(edges) * np.roll(norm(edges), -1, axis=1))
    size = norm(edges)
    aspect = size.min(1) / size.max(1)
    angular = m.face_adjacency_angles
    good = (
        (ratio.min(1) > 0.21)
        & (aspect > 0.105)
        & (angular < 0.45)
        & (proj.min(1) > proj.max(1) * 0.08)
    )
    skew = abs(np.einsum("ij,ij->i", v[:, 3] - v[:, 1], m.face_normals[a]))
    good &= skew < tol * 5
    score = ratio.min(1) + 0.35 * aspect - 0.35 * angular
    selected = []
    used = mask.copy()
    for idx in np.argsort(-score):
        if good[idx] and not used[a[idx]] and not used[b[idx]]:
            selected.append(idx)
            used[[a[idx], b[idx]]] = True
    return quad[selected], faces[~used]


def fit(m, ref, tol, mask):
    """Project mid-edge and central samples against the original dense STL."""
    import igl

    q, t = quads(m, tol, mask)
    if not len(q):
        raise ValueError("No suitable spline regions")
    xyz = m.vertices
    pairs = np.stack([q, np.roll(q, -1, axis=1)], axis=2).reshape(-1, 2)
    e, index, counts = np.unique(
        np.sort(pairs, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    ids = index.reshape(-1, 4)
    mids = xyz[e].mean(1)
    centers = xyz[q].mean(1)
    p = np.vstack([mids, centers])
    _, _, point = igl.point_mesh_squared_distance(p, ref.vertices, ref.faces)
    move = point - p
    mid, center = move[: len(e)], move[len(e) :]
    dim = norm(xyz[e[:, 1]] - xyz[e[:, 0]])
    reach = np.minimum(dim * 0.07, tol * 0.75)
    good = (counts == 2) & (norm(mid) < reach) & (norm(mid) > tol * 0.006)
    mid[~good] = 0.0
    size = dim[ids].min(1)
    center *= np.minimum(1, np.minimum(tol, size * 0.07) / np.maximum(1e-10, norm(center)))[:, None]
    return q, t, mid, center, e, ids


def grid(v, mid, center):
    # Invert the biquadratic Bernstein basis at 0, 1/2 and 1.
    # Each pair of neighbours uses the same three boundary control points.
    p = np.zeros((3, 3, 3))
    p[0, 0], p[2, 0], p[2, 2], p[0, 2] = v
    p[1, 0], p[2, 1], p[1, 2], p[0, 1] = 0.5 * (v + np.roll(v, -1, axis=0)) + 2 * mid
    p[1, 1] = v.mean(0) + 4 * center - mid.sum(0)
    return p


def prepare_smooth(ref, target):
    import igl

    tol = min(0.05, 0.001 * ref.extents.max())
    m = ref
    if len(ref.faces) > target:
        u, f, *_ = igl.qslim(
            np.asfortranarray(ref.vertices), np.asfortranarray(ref.faces, "i"), target, True
        )
        m = trimesh.Trimesh(u, f, process=False)
        verify(m)
        if m.euler_number != ref.euler_number or len(m.faces) > target * 1.25:
            raise ValueError("decimation changed topology")
    m, mask, groups, fixed = flats(m, tol)
    q, t, mid, center, e, ids = fit(m, ref, tol, mask | fixed)
    t = np.vstack([t, m.faces[fixed]])
    v, mid, center = refine(m, ref, tol, mask | fixed, t, q, mid, center, e, ids)
    records, tri_tags, quad_tags = dense_tags(ref, v, t, q)
    keys = [patch_key(v[row]) for row in q]

    def encode(rejected):
        # Undo only the problematic spans. Straighten shared edges on
        # both sides before rebuilding all control nets from the same data.
        retries = np.array([rejected[key] for key in keys])
        shape = dict(
            vertices=v,
            mid=mid,
            center=center,
            groups=groups,
            triangles=t,
            quads=q,
            edges=e,
            ids=ids,
            retries=retries,
            tri_tags=tri_tags,
            quad_tags=quad_tags,
            records=records,
        )
        data, detail = encode_smooth(**shape)
        return data, detail, shape

    return encode, len(m.faces)


def encode_smooth(
    vertices,
    mid,
    center,
    groups,
    triangles,
    quads,
    edges,
    ids,
    retries,
    tri_tags,
    quad_tags,
    records,
):
    v, t, q = vertices, triangles, quads
    blocked = retries > 0
    local_mid, local_center = mid.copy(), center.copy()
    local_mid[ids[blocked]] = 0
    local_center[blocked] = 0
    w = Writer(v)
    for origin, normal, loops in groups:
        w.face(
            [
                [w.edge(a, b) for a, b in zip(poly, poly[1:] + poly[:1], strict=True)]
                for poly in loops
            ],
            w.plane(origin, normal),
        )
    for tri, tag in zip(t, tri_tags, strict=True):
        a, b, c = tri
        edges = [w.edge(a, b), w.edge(b, c), w.edge(c, a)]
        w.face([edges], w.plane(v[a], unit(np.cross(v[b] - v[a], v[c] - v[a]))), tag=tag)
    grids = np.array(
        [
            grid(v[row], local_mid[current], delta)
            for row, current, delta in zip(q, ids, local_center, strict=True)
        ]
    )
    stats = emit(w, v, q, ids, grids, local_mid, quad_tags, retries)
    details = feature_report(records, w)
    details.update(
        spline_spans=len(q) - int(np.sum(retries > 1)),
        joined_boundaries=len(q) - int(np.sum(retries > 1)) - sum(stats.values()),
        split_to_planes=int(np.sum(retries > 1)),
        spans_per_face={str(k): num for k, num in sorted(stats.items())},
        repaired_spans=int(blocked.sum()),
    )
    return w.finish(), details
