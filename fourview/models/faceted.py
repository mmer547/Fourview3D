"""Piecewise planar two-axle body. All fitted lengths use the same scale as car."""

import numpy as np
import trimesh

from .. import calibrated
from . import car, panels

LABELS = (
    car.LABELS[:4]
    + ["nose_bevel"]
    + car.LABELS[5:10]
    + ["front_height", "rear_height", "ridge_x", "ridge_half_width", "rear_taper"]
)


def sections(s):
    w, h, f, b, cut = s[:5]
    front, rear, ridge, top, taper = s[10:]
    end = car.L / 2

    def profile(x, width, base, belt, cap, z):
        return np.array(
            [
                [x, sign * y, height]
                for sign in [-1, 1]
                for y, height in [(width - 1, base), (width, belt), (cap, z)]
            ]
        )

    return [
        profile(-end, w - cut, f + 2, front - 1, w - cut, front),
        profile(-end + cut, w, f + 1, front, w - 0.3, front + 0.6),
        profile(ridge, w, f, b, top, h),
        profile(end, w - taper, f + 2, rear - 1, w - taper - 0.3, rear),
    ]


def components(s):
    stations = sections(s)
    body = [np.vstack([left, right]) for left, right in zip(stations, stations[1:], strict=False)]
    wheels = car.wheels(s[0], *s[5:10])
    return body + wheels


def basis():
    parts = components(np.zeros(len(LABELS)))
    starts = np.cumsum([0] + [len(v) for v in parts])
    base = np.vstack(parts)
    deriv = np.stack([np.vstack(components(e)) - base for e in np.eye(len(LABELS))], axis=2)
    return base, deriv, list(zip(starts, starts[1:], strict=False))


BASE, BASIS, PARTS = basis()


def model(s):
    return BASE + BASIS @ s, BASIS, PARTS


def constraints(s):
    w, h, f, b, cut, r, front_axle, rear_axle = s[:8]
    front, rear, ridge, top, taper = s[10:]
    return np.maximum(
        [
            top - w + 0.3,
            b + 1 - h,
            front + 2 - h,
            rear + 1 - h,
            f + 4 - front,
            f + 4 - rear,
            2 * r + 0.25 - b,
            r - front_axle - car.L / 2,
            r + rear_axle - car.L / 2,
        ],
        0.0,
    )


def fit(samples, s, p, limits, confidence, register):
    # A roof ridge with two slopes is a competing hypothesis, not a car identity.
    w, h = s[:2]
    prior = np.r_[
        s[:3], 0.64 * h, 2.5, s[5:10], 0.5 * h, 0.68 * h, (s[12] + s[15]) * 0.5, 0.8 * w, 0.6, p
    ]
    low = np.r_[limits[0][:10], 8, 8, -19, 6, 0, limits[0][-4:]]
    low[2] = max(low[2], 2)
    high = np.r_[limits[1][:10], 24, 26, 17, 18, 3, limits[1][-4:]]
    weights = np.r_[confidence[:10], 0.3, 0.3, 0.14, 0.55, 1.0, confidence[-4:]]
    return calibrated.fit(
        samples, model, prior, weights, (low, high), constraints, register=register
    )


def solid(s, box=None, depth=None, *, details=None, pitch=None):
    from manifold3d import Manifold

    w, h, f, b, cut, r, x1, x2, poke, thick = s[:10]
    stations = sections(s)
    body = Manifold()
    for left, right in zip(stations, stations[1:], strict=False):
        body += Manifold.hull_points(np.vstack([left, right]))
    if details is not None:
        body = panels.engrave(body, s, *details)
    if box is not None and depth:
        lo, hi, half = box
        floor = s[11] - depth
        body -= Manifold.cube((hi - lo, 2 * half, h + 1)).translate((lo, -half, floor))
        if pitch and hi - lo > 2:
            for i in range(-int((half - 0.6) / pitch), int((half - 0.6) / pitch) + 1):
                body += Manifold.cube((hi - lo - 1, 0.3 * pitch, 0.4)).translate(
                    (lo + 0.5, (i - 0.15) * pitch, floor - 0.1)
                )
    for axle in (x1, x2):
        for sign in [-1, 1]:

            def cylinder(inner, outer, radius, axle=axle, sign=sign):
                return (
                    Manifold.cylinder(outer - inner, radius, circular_segments=48)
                    .rotate((-90 * sign, 0, 0))
                    .translate((axle, inner * sign, r))
                )

            outer = w + poke
            inner = outer - thick
            body -= cylinder(inner - 0.5, w + 3, r + car.arch_gap(r))
            body += cylinder(0, inner + 1, 0.42 * r)
            body += cylinder(inner, outer, r)
    mesh = body.to_mesh64()
    return trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts, process=False)


def build(cameras, views, s, pose, stats):
    from ..mesh import printable

    place = calibrated.placement(pose)
    scale = place[0]
    box, depth, evidence = opening(cameras, views, s, pose)
    if box is not None and depth is None:
        stats["opening_skipped"] = "seam_depth_unconfirmed"
    if depth:
        stats["assumed_rib_height_mm"] = float(0.3 * scale)
        stats["opening_bounds_mm"] = (np.array(box) * scale).tolist()
    pitch = evidence[0]["pitch_mm"] / scale if depth else None
    side = panels.detect(cameras, views, place, sections(s), s)
    if side is not None:
        j, pair, lines, glass = side
        if pair is None and not len(lines) and not glass:
            return solid(s, box, depth, pitch=pitch), s, box, depth, evidence
        refined = s.copy()
        if pair is not None:
            radius, ax, bx = pair
            if min(ax + car.L / 2, car.L / 2 - bx) > radius and radius > s[2] * 0.72:
                refined[5:8] = pair
            else:
                pair = None
        try:
            trial = printable(solid(refined, box, depth, details=(lines, glass), pitch=pitch))
            expected = np.array([car.L, 2 * (s[0] + max(0.0, s[8])), s[1]])
            if np.any(trial.extents > expected + 0.01):
                raise ValueError("側面補正の範囲が車体を超えました。")
        except ValueError:
            stats["side_detail_skipped"] = "unsafe_solid"
        else:
            stats["side_features"] = dict(
                view=j + 1,
                wheels=pair is not None,
                panel_x_mm=(lines * scale).tolist(),
                window_count_per_side=len(glass),
                assumed_inset_mm=float(0.45 * scale),
            )
            return trial, refined, box, depth, evidence
    return solid(s, box, depth, pitch=pitch), s, box, depth, evidence


def opening(cameras, views, s, pose):
    """A dark roof alone is insufficient. Require ribs and a second view of their seam."""
    from .. import ribs

    place = calibrated.placement(pose)
    scale, R, t = place
    eyes = (np.array([c.eye for c in cameras]) - t) @ R / scale
    directions = eyes / np.linalg.norm(eyes, axis=1, keepdims=True)
    top = int(directions[:, 2].argmax())
    if directions[top, 2] < 0.87 or eyes[top, 2] <= s[11]:
        return None, None, []
    x = np.arange(0, car.L / 2, 0.125)
    z = s[11]

    def tile(j, width):
        y = np.arange(-width * s[0], width * s[0], 0.125)
        return ribs.rectify(cameras[j], views[j][0], x, y, z, place)

    roof = tile(top, 0.67)
    run = ribs.strip(roof)
    if run is None:
        return None, None, []
    a, b, pitch = run
    if x[b] < 0.35 * car.L or x[a] < s[12] + 2:
        return None, None, []
    # Keep a solid lip and side walls. The ribbed area supports the length,
    # but the photographs do not directly measure the wall thickness.
    half = min(s[13], s[0] - s[14]) - 1.1
    box = (max(x[a] - 1, s[12] + 1), min(x[b] + 1, car.L / 2 - 1), half)
    center = ribs.seam(roof, a + 0.18 * (b - a), b - 0.18 * (b - a), pitch)
    evidence = [dict(view=top + 1, axis="rib_pitch", pitch_mm=float(pitch * 0.125 * scale))]
    if center is None:
        return box, None, evidence
    depths = []
    for j, (forward, _, up) in enumerate(directions):
        if j == top or forward < 0.4 or not 0.3 < up < 0.9 or eyes[j, 2] <= z:
            continue
        index = ribs.seam(tile(j, 0.87), center + 6, len(x) - 8, pitch)
        if index is None:
            continue
        depth = ribs.depth_at_seam(x[center], x[index], eyes[top], eyes[j], z)
        if depth is not None and 1.3 < depth < min(11, z - s[2] - 2):
            evidence.append(dict(view=j + 1, axis="transverse_seam", depth_mm=depth * scale))
            depths.append(depth)
    if not depths or np.ptp(depths) > 1.35:
        return box, None, evidence
    return box, float(np.median(depths)), evidence
