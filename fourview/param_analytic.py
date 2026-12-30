"""Drive the support surfaces of a fitted analytic B-rep."""

import numpy as np
import trimesh

from .analytic import Cylinder, Plane, corners, detect, encode_analytic, topology
from .brep import norm
from .cad_features import analytic_features


def setup(geometry):
    m = trimesh.Trimesh(geometry["vertices"], geometry["faces"], process=False)
    labels, shapes = detect(m)
    nodes, out = topology(m, labels)
    xyz = corners(m, shapes, nodes, out)
    records, tags = analytic_features(xyz, shapes, out)
    return m, shapes, nodes, out, xyz, records, tags


def wall_pairs(shapes, walls):
    # Order the positive-facing pair axes by their dominant world direction.
    normals = np.array([shapes[i].normal for i in walls])
    if len(normals) != 4:
        return []
    pairs = []
    for i, n in zip(walls, normals, strict=True):
        k = np.argmax(abs(n))
        if n[k] < 0:
            continue
        matches = [j for j in walls if shapes[j].normal @ n < -0.999999]
        if len(matches) != 1:
            return []
        j = matches[0]
        width = (shapes[j].center - shapes[i].center) @ n
        if width <= 0:
            return []
        pairs.append((int(k), i, j, width))
    return sorted(pairs) if len(pairs) == 2 else []


def supports(c, shapes, out, walls):
    ids = {j for w in walls for loop in out[w] for q, j in loop}
    return [
        shapes[j]
        for j in sorted(ids)
        if isinstance(shapes[j], Plane)
        and abs(shapes[j].normal @ c.axis) < 1e-5
        and abs(abs(shapes[j].gap(c.center)) - c.radius) < 1e-5
    ]


def controls(state):
    _, shapes, _, out, _, records, tags = state
    for record in records:
        key = record["id"]
        walls = sorted(i for i, tag in tags.items() if tag == key)
        if not walls:
            continue
        c = shapes[walls[0]]
        if record.get("profile") == "rectangular":
            pairs = wall_pairs(shapes, walls)
            for name, (_, i, j, width) in zip(("width", "height"), pairs, strict=False):
                yield key + "." + name, float(width), ("wall", i, j)
        if record.get("profile") == "round" and isinstance(c, Cylinder):
            yield key + ".diameter", 2 * c.radius, ("bore", walls[0])
        if record["kind"] == "fillet":
            tangents = supports(c, shapes, out, walls)
            if len(tangents) == 2:
                yield key + ".radius", c.radius, ("round", walls[0], tangents)
        if record["kind"] == "cylinder" and len(walls) > 1 and not supports(c, shapes, out, walls):
            yield key + ".diameter", 2 * c.radius, ("bore", walls[0])
        if record["kind"] == "blind_hole":
            direction = np.array(record["direction"])
            end = np.array(record["mouth_mm"]) + direction * record["depth_mm"]
            neighbors = {j for w in walls for loop in out[w] for q, j in loop}
            caps = [
                j
                for j in neighbors
                if isinstance(shapes[j], Plane)
                and abs(shapes[j].gap(end)) < 1e-5
                and len(out[j]) == 1
                and all(k in walls for q, k in out[j][0])
            ]
            if len(caps) == 1:
                yield key + ".depth", record["depth_mm"], ("cap", caps[0], direction)


def analytic_model(state, values):
    m, shapes, nodes, out, xyz, records, tags = state
    controls0 = list(controls(state))
    requested = {k: v for k, v, _ in controls0}
    for key, original, (kind, i, *other) in controls0:
        target = values.get(key, original)
        if target == original:
            continue
        requested[key] = target
        s = shapes[i]
        delta = target - original
        if kind == "wall":
            for j in [i, other[0]]:
                shapes[j].center = shapes[j].center - 0.5 * delta * shapes[j].normal
        elif kind == "cap":
            s.center = s.center + delta * other[0]
        elif kind == "bore":
            s.radius = target / 2
        else:
            # Offset the axis so the fillet remains tangent to BOTH support planes.
            planes = other[0]
            matrix = np.array([p.normal for p in planes] + [s.axis])
            rhs = np.array([np.sign(p.gap(s.center)) * delta for p in planes] + [0])
            s.center = s.center + np.linalg.solve(matrix, rhs)
            s.radius = target

    if any(values.get(k, v) != v for k, v, _ in controls0):
        # Preserve angular positions of the seam vertices of a split circular bore.
        seed = xyz.copy()
        for i, nb in nodes.items():
            cyl = [shapes[j] for j in nb if isinstance(shapes[j], Cylinder)]
            if len(cyl) >= 2 and all(c is cyl[0] for c in cyl):
                c = cyl[0]
                a = seed[i] - c.center
                r = a - c.axis * (a @ c.axis)
                seed[i] += r * (c.radius / norm(r) - 1)
        m.vertices = seed
        updated = corners(m, shapes, nodes, out, travel=np.inf)
        # An edge reversing direction indicates a wall or feature collision.
        for loops in out.values():
            for loop in loops:
                for q, _ in loop:
                    a, b = q[0], q[-1]
                    if (updated[a] - updated[b]) @ (xyz[a] - xyz[b]) <= 0:
                        raise ValueError("寸法変更で辺が反転します。変更量を小さくしてください。")
        xyz = updated
        records, after_tags = analytic_features(xyz, shapes, out)
        if after_tags != tags:
            raise ValueError("変更により設計要素が失われました。")
        actual = {k: v for k, v, _ in controls((m, shapes, nodes, out, xyz, records, tags))}
        if any(abs(actual.get(k, -1) - v) > 1e-4 for k, v in requested.items()):
            raise ValueError("指定寸法を維持できません。")
    scale = values.get("model.scale", 1.0)
    if scale != 1:
        xyz = xyz * scale
        for s in {id(s): s for s in shapes.values()}.values():
            s.center = s.center * scale
            if isinstance(s, Cylinder):
                s.radius *= scale
        records, tags = analytic_features(xyz, shapes, out)
    return encode_analytic(xyz, shapes, out, records, tags)
