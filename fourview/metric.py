"""Category-independent metric reconstruction on the Fourview3D board."""

from dataclasses import replace
from itertools import combinations

import cv2 as cv
import numpy as np
import trimesh
from scipy import ndimage

from . import matte, refine
from .capture import read_pixels
from .geometry import rot
from .markers import (
    DICTIONARY,
    LOCATIONS,
    SIDE,
    calibrate,
    corners,
    detect_corners,
    principal,
)
from .mesh import isosurface, printable
from .native import rasterize
from .result import Result


def partial_ink(gray, camera, white, *, blurred=False):
    """Mask visible ink on partially occluded tags, without erasing their occluders."""
    ink = np.zeros_like(gray)
    h, w = gray.shape
    for i in range(len(LOCATIONS)):
        if i in camera.tags:
            continue
        xyz = np.column_stack([corners(i), np.zeros(4)])
        if (xyz @ camera.R[2] + camera.t[2]).min() <= 1:
            continue
        uv = camera.project(xyz).astype("f")
        if cv.contourArea(uv) < 100:
            continue
        x, y = np.maximum(0, np.floor(uv.min(0)).astype(int) - 4)
        X, Y = np.minimum([w, h], np.ceil(uv.max(0)).astype(int) + 5)
        if x >= X or y >= Y:
            continue
        tile = gray[y:Y, x:X]
        quad = (uv - [x, y]).astype("f")
        canonical = np.array([[0, 0], [60, 0], [60, 60], [0, 60]], "f") - 0.5
        pattern = cv.aruco.generateImageMarker(DICTIONARY, i, 60)
        rect = cv.warpPerspective(
            tile, cv.getPerspectiveTransform(quad, canonical), (60, 60), borderValue=127
        )
        # Low-angle defocus can destroy the bit centres. Locate the printed
        # pattern by correlation before deciding if a partly hidden tag is ink.
        matched = matte.blurred_tag(tile, quad, pattern) if blurred else None
        if matched is not None:
            ink[y:Y, x:X] |= matched
            continue
        # A dark foreground by itself must not be taken for a marker.
        bits = pattern[5::10, 5::10] > 0
        sample = rect[5::10, 5::10]
        if (sample[bits] > white * 0.78).mean() < 0.55 or (
            sample[~bits] < white * 0.30
        ).mean() < 0.45:
            continue
        black = cv.warpPerspective(
            255 - pattern,
            cv.getPerspectiveTransform(canonical, quad),
            tile.shape[::-1],
            flags=cv.INTER_NEAREST,
        )
        dark = (tile < white * 0.24) & (cv.dilate(black, np.ones((5, 5), np.uint8)) > 0)
        ink[y:Y, x:X] |= cv.dilate(dark.astype("uint8"), np.ones((5, 5), np.uint8))
    return ink


def foreground(rgb, alpha, camera, *, color=False, diagnostics=None):
    """Use the centre cross to select a foreground component on light paper."""
    h, w = rgb.shape[:2]
    px = camera.f / camera.t[2]
    cross = camera.project(np.zeros(3))
    if np.any(cross < 0) or np.any(cross >= [w, h]):
        raise ValueError("台紙中央の十字を画面に入れてください。")
    printed = np.zeros((h, w), np.uint8)
    for quad in camera.tags.values():
        cv.fillConvexPoly(printed, np.rint(quad).astype(np.int32), 1)
    printed = cv.dilate(printed, np.ones((7, 7), np.uint8))
    u, v = np.rint(cross).astype(int)
    r = int(45 * px)
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    value = rgb.max(axis=2)
    patch = gray[max(0, v - r) : v + r + 1, max(0, u - r) : u + r + 1]
    white = max(120.0, np.percentile(patch, 90))
    candidate = (gray < white * 0.375) | (
        (gray < white * 0.65) & (value - rgb.min(axis=2) > white * 0.25)
    )
    if color:
        # Estimate paper colour from the bright part of the same local patch.
        # Remove the colour cast before testing chroma. Shadows stay near neutral.
        crop = rgb[max(0, v - r) : v + r + 1, max(0, u - r) : u + r + 1]
        paper = np.median(crop[patch >= white - 5], axis=0) if patch.size else np.full(3, white)
        balanced = rgb.astype("f") * (white / np.maximum(paper, 80)).astype("f")
        chroma = np.ptp(balanced, axis=2)
        # Avoid expanding a saturated outline into its antialiased fringe.
        level = np.clip(np.percentile(chroma[::3, ::3], 99) * 0.50 - 20, 16, 68)
        candidate |= (gray < white * 0.73) | (chroma > level) | (gray > white + 13)
        printed |= partial_ink(gray, camera, white)
        candidate = cv.morphologyEx(
            candidate.astype("uint8"), cv.MORPH_OPEN, np.ones((3, 3), np.uint8)
        ).astype(bool)
    candidate &= printed == 0
    if alpha is not None:
        candidate &= alpha

    def seed(mask):
        _, labels, stats, centres = cv.connectedComponentsWithStats(mask.astype(np.uint8))
        x, y, dx, dy, area = stats[1:].T
        ok = (
            (area > max(100, gray.size * 0.001))
            & (area < gray.size * 0.8)
            & (x > 1)
            & (y > 1)
            & (x + dx < w - 1)
            & (y + dy < h - 1)
        )
        distance = np.hypot(
            np.maximum(abs(x + dx / 2 - u) - dx / 2, 0), np.maximum(abs(y + dy / 2 - v) - dy / 2, 0)
        )
        ok &= distance < 12 * px
        if not ok.any():
            return 0.0, None
        offset = np.linalg.norm((centres[1:] - [w / 2, h / 2]) / [w, h], axis=1)
        score = np.where(ok, area * np.exp(-4 * offset - 0.3 * distance / px), 0)
        j = score.argmax()
        return score[j], labels == j + 1

    best, selected = seed(candidate)
    # When wires or shadows touch the object, split at local colour/brightness
    # transitions. Restore the edge band only where the source still has ink.
    clutter = selected is None or best < gray.size * 0.01
    if clutter:
        dark = candidate & (value < white * 0.48)
        for width, contrast in [(3, 0.12), (5, 0.12), (9, 0.17), (15, 0.21)]:
            window = np.ones((width, width), np.uint8)
            edge = cv.morphologyEx(value, cv.MORPH_GRADIENT, window)
            score, core = seed(dark & (edge < white * contrast))
            if score > best:
                best = score
                selected = (
                    cv.dilate(core.astype(np.uint8), np.ones((width + 8, width + 8), np.uint8)) > 0
                ) & candidate
    mask = None
    if selected is not None:
        mask = cv.morphologyEx(selected.astype(np.uint8), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        mask = ndimage.binary_fill_holes(mask).astype(np.uint8)
        if clutter:
            mask = cut_edges(rgb, mask, px)
    # Treat the texture pass as a competing matte for neutral materials.
    if color and alpha is None and (mask is None or np.median(chroma[mask > 0]) <= 8):
        printed |= partial_ink(gray, camera, white, blurred=True)
        refined = matte.refine(gray, chroma, white, printed, px, seed, mask)
        if refined is not mask:
            refined = matte.contact_shadow(gray, refined, camera)
            if diagnostics is not None:
                diagnostics["method"] = "board_texture"
        mask = refined
    if mask is None:
        raise ValueError("中央の物体を分離できません。明るい無地の背景で全体を撮影してください。")
    if mask[[0, -1]].any() or mask[:, [0, -1]].any():
        raise ValueError("被写体が画面の端に触れています。余白を取って撮影してください。")
    return mask


def cut_edges(rgb, mask, px):
    """Refine the boundary locally after breaking connections to clutter."""
    k = max(2, min(int(px * 1.35), 32))
    x, y, w, h = cv.boundingRect(mask)
    region = np.s_[max(0, y - 4 * k) : y + h + 4 * k, max(0, x - 4 * k) : x + w + 4 * k]
    m = mask[region]
    box = np.ones((k * 2 + 1, k * 2 + 1), np.uint8)
    labels = np.where(cv.dilate(m, box), np.where(m, cv.GC_PR_FGD, cv.GC_PR_BGD), cv.GC_BGD).astype(
        "uint8"
    )
    core = cv.erode(m, box)
    if not core.any():
        return mask
    labels[core > 0] = cv.GC_FGD
    if not np.any(labels == cv.GC_BGD):
        return mask
    cv.setRNGSeed(4)
    cv.grabCut(np.ascontiguousarray(rgb[region]), labels, None, None, None, 1, cv.GC_INIT_WITH_MASK)
    out = np.zeros_like(mask)
    out[region] = labels % 2
    _, labels, stats, _ = cv.connectedComponentsWithStats(out)
    out = (labels == stats[1:, -1].argmax() + 1).astype(np.uint8)
    out = cv.morphologyEx(out, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return ndimage.binary_fill_holes(out).astype(np.uint8)


def validate_angles(cameras):
    if len(cameras) < 3:
        raise ValueError("裏返す前の写真を3枚以上指定してください。")
    d = np.array([cam.eye for cam in cameras])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    distinct = any(
        all(a @ b < 0.97 for a, b in combinations(triple, 2)) for triple in combinations(d, 3)
    )
    if np.linalg.svd(d, compute_uv=False)[1] < 0.45 or not distinct:
        raise ValueError("少なくとも3方向から撮影し、側面も含めてください。")


def distance(mask):
    inside = mask.astype(np.uint8)
    return cv.distanceTransform(inside, cv.DIST_L2, 5) - cv.distanceTransform(1 - inside, cv.DIST_L2, 5)


def carve(cameras, distances, low, high, step, margin=0.0):
    """Resample each silhouette cone by horizontal slices, intersect in world space."""
    xs, ys, zs = [np.arange(a, b + step, step) for a, b in zip(low, high, strict=True)]
    field = np.empty((len(zs), len(ys), len(xs)), np.float32)
    field[:] = zs[:, None, None]
    grid = np.array([[step, 0, xs[0]], [0, step, ys[0]], [0, 0, 1.0]])
    for cam, dist in zip(cameras, distances, strict=True):
        P = cam.P
        for z, slice_ in zip(zs, field, strict=True):
            H = P[:, [0, 1, 3]] @ grid
            H[:, 2] += z * P[:, 2]
            layer = cv.warpPerspective(
                dist,
                H,
                (len(xs), len(ys)),
                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                borderValue=-1e4,
            )
            depth = H[2, 2]
            if depth <= abs(H[2, 0]) * len(xs) + abs(H[2, 1]) * len(ys) + 1:
                behind = P[2, 0] * xs[None, :] + P[2, 1] * ys[:, None] + P[2, 2] * z + P[2, 3] < 1
                layer[behind] = -1e4
            np.minimum(slice_, layer * (max(1.0, cam.t[2] + z * P[2, 2]) / cam.f) + margin, out=slice_)
    return field


def component(field):
    ids, n = ndimage.label(field > 0)
    if n == 0:
        raise ValueError("輪郭の交差がありません。被写体と台紙の位置を確認してください。")
    return ids == np.bincount(ids.ravel())[1:].argmax() + 1


def seed_cloud(cameras, distances, margin=1.0):
    """Connected coarse visual hull shared by the generic and constrained fits."""
    start = np.array([-104.0, -78.0, -0.5])
    step = 1.0
    coarse = carve(cameras, distances, start, [104.0, 78.0, 180.0], step, margin=margin)
    occupied = component(coarse)
    coords = np.argwhere(occupied)[:, ::-1] * step + start
    lo, hi = coords.min(0), coords.max(0)
    if (
        np.any(lo[:2] <= start[:2] + 1)
        or np.any(hi >= [103, 77, 179])
        or lo[2] > 6
        or len(coords) < 100
    ):
        raise ValueError("台紙の中央に収まる物体を撮影し、向きと背景を確認してください。")
    return coords


def bounds(cameras, distances):
    coords = seed_cloud(cameras, distances)
    return coords.min(0), coords.max(0)


def surface(field, origin, step):
    main = component(field)
    field[~main & (field > 0)] = -step
    # A silhouette hull cannot support sealed internal bubbles. Fill isolated
    # sub-voxel pockets before marching cubes and avoid float32 sliver faces.
    field[ndimage.binary_fill_holes(main) & ~main] = step
    eps = step * 0.001
    field[(field >= -eps) & (field <= 0)] = -eps
    field[(field < eps) & (field > 0)] = eps
    verts, faces = isosurface(np.ascontiguousarray(field.transpose(2, 1, 0)), step)
    mesh = trimesh.Trimesh(verts + origin, faces)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def register(mesh, cam, mask, flipped=False):
    """Fit in-plane placement only. Never change the board calibration or scale."""
    if flipped:
        if (
            cam.eye[2] < mesh.extents[2] + 10
            or cam.eye[2] / np.linalg.norm(cam.eye) < 0.70
            or abs(cam.R[2, 2]) < 0.4
        ):
            raise ValueError("裏返した対象を上から、少し離れて撮影してください。")
        cam = replace(cam, R=cam.R @ np.diag([-1, 1, -1]), t=cam.t + cam.R[:, 2] * mesh.extents[2])
    obs = refine.Observation(mask)
    edges = mesh.face_adjacency_edges, mesh.face_adjacency
    state = np.zeros(3)
    if flipped:
        # Start near the observed silhouette centre on the exposed base plane.
        x, y, w, h = cv.boundingRect(mask)
        q = cam.project(mesh.vertices)
        shift = np.array([x + w / 2, y + h / 2]) - (q.min(0) + q.max(0)) / 2
        state[:2] = np.linalg.solve(cam.R[:2, :2], shift) * cam.t[2] / cam.f
        state[:2] = np.clip(state[:2], -15, 15)
    sigma = np.array([8.0, 8.0, 0.10]) if flipped else np.array([1.5, 1.5, 0.025])
    best = -1
    for k in range(8 if flipped else 4):
        R = np.eye(3)
        R[:2, :2] = rot(state[2])
        current = replace(cam, R=cam.R @ R, t=cam.t + cam.R[:, :2] @ state[:2])
        c = refine.Camera.from_record(current.pose(), mask.shape)
        match = obs.constraint(mesh, c, mesh.vertices, edges)
        if match is None:
            break
        score, error, weights, _, D, xyz = match
        if score > best:
            best = score
            chosen = current, state.copy()
        tol = max(1.0, obs.span * (0.02 if k < 2 else 0.006))
        wt = np.sqrt(weights * 100 / max(weights.sum(), 1) / (error**2 + tol**2))
        yaw = xyz[:, 0] * D[:, 1] - xyz[:, 1] * D[:, 0]
        J = np.column_stack((D[:, :2] @ R[:2, :2].T, yaw)) * wt[:, None]
        reg = np.diag(1 / sigma**2)
        delta = np.linalg.solve(J.T @ J + reg, J.T @ (error * wt) + reg @ state)
        state = np.clip(state - delta, -2 * sigma, 2 * sigma)
        if np.linalg.norm(delta / sigma) < 0.005:
            break
    if best < 0.45:
        raise ValueError("投影と写真の位置が合いません。向きと底面の設定を確認してください。")
    return chosen


def tighten(field, mesh, origin, step, cameras, views):
    """Trim the unobserved tips at intersections of silhouette cones.

    For every hit ray, at least one point must survive. Its near and far
    intersections give a necessary lower bound on each box dimension.
    Ignore the most extreme 0.2% of projected pixels to limit speckles.
    """
    lower, upper = [], []
    for c, (_, mask) in zip(cameras, views, strict=True):
        q = mesh.vertices @ c.R.T + c.t
        if q[:, 2].min() <= 1:
            raise ValueError("対象から少し離れて撮影してください。")
        uv = c.project(mesh.vertices)
        # Reciprocal depth interpolates linearly over a projected triangle.
        depth = 1 / q[:, 2]
        near, _ = rasterize(mesh, uv, c.shape, depth)
        far, idx = rasterize(mesh, uv, c.shape, -depth)
        y, x = np.nonzero((idx >= 0) & (mask > 0))
        if not len(x):
            raise ValueError("投影が写真の輪郭と重なりません。")
        stride = max(1, len(x) // 80000)
        y, x = y[::stride], x[::stride]
        rays = (
            np.column_stack(((np.column_stack((x, y)) - principal(c.shape)) / c.f, np.ones(len(x))))
            @ c.R
        )
        a = c.eye + rays / near[y, x, None]
        b = c.eye - rays / far[y, x, None]
        lower.append(np.quantile(np.maximum(a, b), 0.002, axis=0))
        upper.append(np.quantile(np.minimum(a, b), 0.998, axis=0))
    # Bound the correction on poorly observed axes. Keep the contact plane.
    low = np.minimum(np.min(lower, 0), mesh.bounds[0] + 0.1 * mesh.extents)
    high = np.maximum(np.max(upper, 0), mesh.bounds[1] - 0.1 * mesh.extents)
    low[2] = 0
    # Smooth sub-grid aliasing, leaving the contact plane and fitted limits sharp.
    np.clip(field, -3 * step, 3 * step, out=field)
    smooth = ndimage.gaussian_filter(field, 1.1, mode="nearest")
    # The first slice lies below the paper. Keep the base at z=0.
    smooth[:2] = field[:2]
    field = smooth
    for j, dim in enumerate(field.shape[::-1]):
        p = origin[j] + step * np.arange(dim)
        shape = [1, 1, 1]
        shape[2 - j] = dim
        np.minimum(field, np.minimum(p - low[j], high[j] - p).reshape(shape), out=field)
    return surface(field, origin, step)


def board_metadata(calibrated, flip_last=False):
    return {
        "side_mm": SIDE,
        "flip_last": flip_last,
        "frames": [
            {
                "ids": sorted(c.tags),
                "rms_px": round(c.error, 3),
                "anchor": bool(c.anchor),
                "image_wh": list(c.shape[::-1]),
                "board_pose": c.pose(),
            }
            for c in calibrated
        ],
    }


def reconstruct_masks(cameras, views, *, flip_last=False):
    """Reusable geometry stage, also accepts externally measured camera poses and masks."""
    if len(cameras) != len(views):
        raise ValueError("カメラの数と画像の数が一致しません。")
    cameras = list(cameras)
    calibrated = cameras.copy()
    upright = len(cameras) - int(flip_last)
    validate_angles(cameras[:upright])
    distances = [distance(mask) for rgb, mask in views]
    lo, hi = bounds(cameras[:upright], distances[:upright])
    step = float(max(0.12, max(hi - lo) / 200))
    origin = lo - 5
    origin[2] = -step / 2
    rough = surface(
        carve(cameras[:upright], distances[:upright], origin, hi + 5, step * 2, margin=0.22),
        origin,
        step * 2,
    )
    placements = []
    for j, c in enumerate(cameras):
        cameras[j], move = register(rough, c, views[j][1], j == upright)
        placements.append(move.round(4).tolist())
    field = carve(cameras, distances, origin, hi + 5, step, margin=0.12)
    hull = surface(field, origin, step)
    mesh = printable(tighten(field, hull, origin, step, cameras, views))
    warnings = ["輪郭から得た外形です。凹み・穴・内部の流路は保証されません。"]
    if any(len(c.tags) < 4 for c in cameras):
        warnings.append("マーカーが少ない写真では、他の写真の焦点距離を併用しています。")
    report = {
        "used": len(views),
        "status": "inspect",
        "message": "台紙基準の幅 × 奥行き × 高さです。",
        "warnings": warnings,
        "size_mm": mesh.extents.round(3).tolist(),
        "pose": [c.pose() for c in cameras],
        "board": {
            "hull_size_mm": hull.extents.round(3).tolist(),
            "placement_xy_mm_yaw_rad": placements,
            **board_metadata(calibrated, flip_last),
            "grid_mm": round(step, 4),
        },
    }
    return Result(mesh, report, views)


def capture_board(source, *, flip_last=False, diagnostics=None, color=False):
    if not isinstance(flip_last, bool):
        raise TypeError("flip_last は真偽値で指定してください。")
    samples = []
    observations = []
    for i in range(5):
        image = source(i)
        if image is None:
            continue
        if i != len(samples):
            raise ValueError("ファイル名は0から始まる連番にしてください。")
        rgb, alpha = read_pixels(image)
        samples.append((rgb, alpha))
        observations.append(detect_corners(rgb))
    if len(samples) < 3 + int(flip_last):
        raise ValueError("台紙上の写真が3枚以上必要です。底面写真は最後に追加します。")
    cameras = calibrate(observations, [rgb.shape[:2] for rgb, _ in samples])
    views = []
    for i, ((rgb, alpha), cam) in enumerate(zip(samples, cameras, strict=True), 1):
        try:
            info = {"method": "board_color" if color else "board"}
            mask = foreground(rgb, alpha, cam, color=color, diagnostics=info)
        except ValueError as e:
            raise ValueError(f"{i}枚目　{e}") from e
        views.append((rgb, mask))
        if diagnostics is not None:
            diagnostics.append(
                {
                    "view": i,
                    **info,
                    "foreground_pct": round(100 * float(mask.mean()), 3),
                }
            )
    return cameras, views


def estimate(source, *, flip_last=False, diagnostics=None, color=False):
    cameras, views = capture_board(
        source, flip_last=flip_last, diagnostics=diagnostics, color=color
    )
    return reconstruct_masks(cameras, views, flip_last=flip_last)


def split_holdout(source):
    """Keep the validation frame away from segmentation, calibration and fitting."""
    blobs = [source(i) for i in range(5)]
    if blobs[-1] is None:
        blobs.pop()
    if any(b is None for b in blobs):
        raise ValueError("検証用の写真を含め、台紙上で撮影した4〜5枚を連番で指定してください。")
    last = blobs.pop()
    return (lambda i: blobs[i] if i < len(blobs) else None), last


def validate_view(result, blob, *, color=False):
    """Project once with marker pose only. No fitting or registration to the withheld mask."""
    from .diagnostics import compare

    rgb, alpha = read_pixels(blob)
    frames = result.report["board"]["frames"]
    ratio = np.median([f["board_pose"]["focal_px"] / max(f["image_wh"]) for f in frames])
    try:
        camera = calibrate([detect_corners(rgb)], [rgb.shape[:2]], focal=ratio)[0]
        mask = foreground(rgb, alpha, camera, color=color)
        if (result.mesh.vertices @ camera.R[2] + camera.t[2]).min() <= 1:
            raise ValueError("レンズを少し離してください。")
    except ValueError as exc:
        raise ValueError(f"検証用の写真　{exc}") from exc
    uv = camera.project(result.mesh.vertices)
    _, indices = rasterize(result.mesh, uv, mask.shape)
    foreground_rgb = np.where(mask[:, :, None] > 0, rgb, np.uint8(230))
    score = compare(result.files, "holdout", foreground_rgb, mask, indices >= 0)
    result.report["holdout"] = dict(
        view=len(frames) + 1, mask_iou_pct=score, frame=board_metadata([camera])["frames"][0]
    )
