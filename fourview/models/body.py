"""Implicit union of the fitted garment and body segments. Coordinates in height units."""

import numpy as np
import trimesh

from ..mesh import fit_size, isosurface, verify


def surface(f, step=6.0, plate=False):
    n = f.nodes
    rows = np.array(list(n.values()))
    parts = [
        (kind, n[a], n[b], 26 if "Shoulder" in a else 7 if kind == "ball" else 15)
        for kind, a, b in f.body.parts
        if kind != "loft"
    ]
    # Keep a heel attached even with thin trousers and shallow shoes.
    for side in "LR":
        a = n[side + "Ankle"].copy()
        b = n[side + "Shoe"].copy()
        a[3:] *= 0.76
        b[0] += 0.23 * b[3]
        b[3:] = min(b[4], b[5]) * 0.75
        parts.append(("stroke", a, b, 9))
    margin = 40 + 2 * step
    lower = (rows[:, :3] - rows[:, 3:]).min(0) - margin
    upper = (rows[:, :3] + rows[:, 3:]).max(0) + margin
    if plate:
        shoes = np.array([n[s + "Shoe"] for s in "LR"])
        c = shoes[:, :2].mean(0)
        radius = np.maximum([177, 245], (abs(shoes[:, :2] - c) + shoes[:, 3:5]).max(0) * 1.29)
        lower[:2] = np.minimum(lower[:2], c - radius - margin)
        upper[:2] = np.maximum(upper[:2], c + radius + margin)
        lower[2] -= 55
    axes = [np.arange(l, h, step, dtype=np.float32) for l, h in zip(lower, upper)]
    F = np.full(tuple(map(len, axes)), 999, dtype="f")

    def region(lo, hi):
        win = tuple(
            slice(*np.searchsorted(ar, [a - margin, b + margin])) for ar, a, b in zip(axes, lo, hi)
        )
        return (F[win], *np.ix_(*(ar[r] for ar, r in zip(axes, win))))

    rings = np.array([n[k] for k in f.body.sections])
    box, x, y, z = region((rings[:, :3] - rings[:, 3:]).min(0), (rings[:, :3] + rings[:, 3:]).max(0))
    cx, rx, ry = [np.interp(z, rings[:, 2], rings[:, i]).astype("f") for i in (0, 3, 4)]
    box[:] = np.maximum(
        (np.hypot((x - cx) / rx, y / ry) - 1) * np.minimum(rx, ry),
        np.maximum(rings[0, 2] - z, z - rings[-1, 2]),
    )
    for kind, a, b, tau in parts:
        u = np.array([a, b], dtype="f")
        box, x, y, z = region((u[:, :3] - u[:, 3:]).min(0), (u[:, :3] + u[:, 3:]).max(0))
        X, Y, Z = x - u[0, 0], y - u[0, 1], z - u[0, 2]
        if kind == "ball":
            rx, ry, rz = u[0, 3:]
            v = (np.sqrt((X / rx) ** 2 + (Y / ry) ** 2 + (Z / rz) ** 2) - 1) * min(rx, ry, rz)
        else:
            d = u[1, :3] - u[0, :3]
            t = ((X * d[0] + Y * d[1] + Z * d[2]) / max(d @ d, 1.0e-6)).clip(0, 1)
            v = (
                np.sqrt((X - t * d[0]) ** 2 + (Y - t * d[1]) ** 2 + (Z - t * d[2]) ** 2)
                - u[0, 3]
                - t * (u[1, 3] - u[0, 3])
            )
        box[:] = np.minimum(v, box) - np.maximum(tau - abs(v - box), 0) ** 2 / (4 * tau)
    if plate:
        box, x, y, z = region(np.r_[c - radius, -883], np.r_[c + radius, -838])
        side = (np.hypot((x - c[0]) / radius[0], (y - c[1]) / radius[1]) - 1) * min(radius)
        cap = np.maximum(z + 838, -883 - z)
        box[:] = np.minimum(box, np.maximum(cap, side + np.maximum(0, cap + 8)))
    F[abs(F) < 0.001 * step] = 0.001 * step
    v, t = isosurface(F, step, ascending=True)
    mesh = trimesh.Trimesh(v.astype(float) + lower, t, process=False)
    if mesh.volume < 0:
        mesh.invert()
    verify(mesh)
    return mesh


def normalized(mesh, height=1700.0, ground=False):
    m = mesh.copy()
    origin, scale = fit_size(m, height, 2, center=True, ground=ground)
    return m, origin, scale
