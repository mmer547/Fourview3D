"""Two-axle prior for marker-based images, in arbitrary input order."""

from types import SimpleNamespace

import cv2 as cv
import numpy as np

from .. import calibrated, metric
from ..geometry import rot
from ..markers import principal
from ..mesh import printable
from ..result import Result
from . import car, faceted


def initial(xyz, *, trim=False):
    # The front faces 01 FRONT (-Y). Recover the small alignment error on the paper.
    rect = cv.minAreaRect(xyz[:, :2].astype("f"))
    yaw = np.deg2rad((rect[2] + 45) % 90 - 45 + 90)
    center = np.asarray(rect[0])
    xy = (xyz[:, :2] - center) @ rot(yaw)
    length, width = np.ptp(xy, axis=0)
    if not 10 < length < 149 or width <= 0 or not 1.15 < length / width < 5:
        raise ValueError("車体前方を01 FRONTに向け、側面と上面も写してください。")
    ratio = length / car.L
    w = width * 0.5 / ratio
    x = xy[:, 0] / ratio
    z = xyz[:, 2] / ratio
    # Crossings between silhouette cones form narrow spikes above broad roofs.
    h = np.percentile(z, 97.5) if trim else z.max()
    nose = z[(x < -25) & (x > -32)]
    belt = np.clip(
        np.percentile(nose, 94 if trim else 99) if len(nose) else h * 0.55, h * 0.4, h * 0.75
    )
    levels = []
    for t in (0.14, 0.64, 0.94):
        xx = x[z > belt + t * (h - belt)]
        levels.append([xx.min(), xx.max()])
    s = np.r_[
        w,
        h,
        3.3,
        belt,
        2,
        5.8,
        -22,
        22,
        0.0,
        5.5,
        np.transpose(levels).ravel(),
        w - 1,
        w - 2.5,
        w - 3.0,
    ]
    return np.clip(s, car.LOW + 0.01, car.HIGH - 0.01), np.r_[ratio, yaw, center]


def model(s):
    if len(s) == car.N:
        v, basis, parts = car.vertices(s), car.BASIS.copy(), car.PARTS
    else:
        v, basis = car.warp_points(car.FBASE + car.FBASIS @ s[: car.N], s, s[car.N :], True)
        parts = car.FPARTS
    # Car support points are height-centred. The tyres sit on the board.
    v[:, 2] += s[1] * 0.5
    basis[:, 2, 1] += 0.5
    return v, basis, parts


def solve(xyz, cameras, views):
    samples = calibrated.observations(cameras, views)
    s, p = initial(xyz)
    low = np.r_[car.LOW, p[0] * 0.72, np.pi / 2 - 0.45, p[2:] - 10]
    high = np.r_[car.HIGH, p[0] * 1.28, np.pi / 2 + 0.45, p[2:] + 10]
    confidence = np.r_[1 / car.SIGMA, 10 / p[0], 5, 0.3, 0.3]
    simple = calibrated.fit(samples, model, np.r_[s, p], confidence, (low, high), car.constraints)
    # Refit from a broad-roof seed when a narrow spike attracts the cabin.
    # Score both fits with identical priors, weights and camera calibration.
    if simple.cost > 80 * len(samples):
        alternative, _ = initial(xyz, trim=True)
        trial = calibrated.fit(
            samples,
            model,
            np.r_[s, p],
            confidence,
            (low, high),
            car.constraints,
            start=np.r_[alternative, p],
        )
        if trial.cost < simple.cost:
            simple = trial

    def extra(x, values):
        return np.r_[x[:-4], values, x[-4:]]

    limits = (extra(low, [-0.35] * 4), extra(high, [0.18] * 4))
    flexible = calibrated.fit(
        samples,
        model,
        extra(simple.x, [0.0] * 4),
        extra(confidence, [18.0] * 4),
        limits,
        car.constraints,
    )
    # Add degrees of freedom only when they pay for the extra parameters.
    best = flexible if flexible.cost < simple.cost * 0.90 else simple
    if best is flexible:
        fuller = calibrated.fit(
            samples,
            model,
            extra(best.x, [0.0] * 4),
            extra(confidence, [18.0] * 4 + [25.0] * 4),
            (extra(limits[0], [-0.32] * 4), extra(limits[1], [0.32] * 4)),
            car.constraints,
        )
        if fuller.cost < best.cost * 0.92:
            best = fuller
    costs = {"standard": float(best.cost)}
    family = "standard"
    if best.cost > 100 * len(samples):
        # Only compensate for board drift when marker reprojection is noisy.
        # Keep the same bounds, calibration and observations for both families.
        register = max(c.error for c in cameras) > 1 and len(samples) >= 4
        seed, _ = initial(xyz, trim=True)
        if register:
            aligned = calibrated.fit(
                samples,
                model,
                np.r_[seed, p],
                confidence,
                (low, high),
                car.constraints,
                register=True,
            )
            costs["registered"] = float(aligned.cost)
            if aligned.cost < 0.88 * best.cost:
                best = aligned
        angular = faceted.fit(samples, seed, p, (low, high), confidence, register)
        costs["faceted"] = float(angular.cost)
        if angular.cost < 0.91 * best.cost:
            best = angular
            family = "faceted"
    return (
        best.x[:-4],
        best.x[-4:],
        dict(
            family=family,
            candidate_costs=costs,
            registration_mm=best.offsets.tolist(),
            cost=float(best.cost),
            rigid_cost=float(simple.cost),
            iterations=int(best.nfev),
            curvature=best.x[car.N : -4].tolist(),
        ),
    )


def opening(cameras, views, s, pose):
    ratio, R, t = calibrated.placement(pose)
    local = []
    center = t + [0, 0, s[1] * ratio / 2]
    for c in cameras:
        depth = (c.R @ center + c.t)[2]
        axes = np.array(c.pose()["rotation"]) @ R
        local.append(
            (
                axes,
                c.f * ratio / depth,
                c.project(center) - principal(c.shape),
                principal(c.shape),
                1 / c.f,
            )
        )
    elev = np.array([p[0][2, 2] for p in local])
    top = int(elev.argmax())
    if elev[top] < 0.87:
        return None, None, []
    obs = [SimpleNamespace(image=view) for view in views]
    box = car.opening(obs[top], local[top], s)
    if box is None:
        return None, None, []
    evidence = []
    for j, p in enumerate(local):
        if 0.28 < elev[j] < 0.94 and j != top:
            evidence.extend(
                dict(view=j + 1, axis=a["axis"], depth_mm=a["depth"] * ratio)
                for a in car.triangulate(obs[j], p, s, box)
            )
    vals = [a["depth_mm"] / ratio for a in evidence]
    depth = float(np.median(vals)) if len(vals) >= 2 and np.ptp(vals) < 1.35 else None
    return box, depth, evidence


def reconstruct(cameras, views):
    xyz = calibrated.seed_volume(cameras, views)
    s, pose, stats = solve(xyz, cameras, views)
    active = cameras
    warnings = ["車輪の奥行きや底面には形状の仮定が含まれます。"]
    if stats["registration_mm"]:
        offsets = stats["registration_mm"]
        delta = calibrated.consensus(cameras, offsets)
        pose = pose.copy()
        pose[2:] += delta
        # This is a change of object origin. Keep every training projection
        # identical, including its depth, while anchoring export to the sheet.
        stats["board_shift_mm"] = delta.tolist()
        shifts = [np.r_[d, 0.0] - c.R[:, :2] @ delta for c, d in zip(cameras, offsets, strict=True)]
        stats["camera_residual_mm"] = np.array(shifts).tolist()
        active = [calibrated.shifted(c, d) for c, d in zip(cameras, shifts, strict=True)]
        warnings.append(
            "輪郭に合わせて各視点の位置を補正しました。台紙の推定値は board に保存しています。"
        )
        saturated = [
            i
            for i, (c, d) in enumerate(zip(cameras, offsets, strict=True), 1)
            if max(abs(np.array(d))) >= 0.99 * calibrated.offset_bound(c)
        ]
        if saturated:
            stats["registration_at_limit"] = saturated
            warnings.append(
                "位置の補正が上限に達した写真があります。台紙の反りや撮影中の移動を確認してください。"
            )
    ratio, R, t = calibrated.placement(pose)
    if stats["family"] == "faceted":
        labels = faceted.LABELS
        mesh, s, box, depth, evidence = faceted.build(active, views, s, pose, stats)
        if stats.get("side_features", {}).get("panel_x_mm") or stats.get("side_features", {}).get(
            "window_count_per_side"
        ):
            warnings.append("側面の線と窓の候補を左右に反映しています。彫りの深さは仮定値です。")
        if depth:
            warnings.append(
                "荷台の深さは縞の横線の視差から推定しました。側壁の厚みは仮定を含みます。"
            )
    else:
        labels = car.LABELS
        box, depth, evidence = opening(active, views, s, pose)
        mesh = car.solid(s, box, depth, curve=stats["curvature"] or None)
    v = mesh.vertices.copy()
    v[:, 2] -= v[:, 2].min()
    mesh.vertices = (v * ratio) @ R.T + t
    mesh = printable(mesh)
    stats.update(
        opening_candidate=box is not None,
        shape_mm=dict(zip(labels, s[: len(labels)] * ratio, strict=True)),
        center_xy_mm=t[:2].tolist(),
        yaw_deg=float(np.rad2deg(pose[1]) - 90),
        opening_depth_mm=depth * ratio if depth else None,
        evidence=evidence,
        assumed_arch_gap_mm=float(ratio * car.arch_gap(s[5])),
    )
    return Result(
        mesh,
        dict(
            status="inspect",
            message="マーカーからカメラと車体寸法を推定しました。",
            used=len(views),
            size_mm=mesh.extents.tolist(),
            pose=[c.pose() for c in active],
            vehicle=stats,
            board=metric.board_metadata(cameras),
            warnings=warnings,
        ),
        views,
    )


def summarize(result, cameras):
    """Report dimensions along the vehicle axes after all surface corrections."""
    report = result.report
    stats = report["vehicle"]
    R = np.eye(3)
    R[:2, :2] = rot(np.radians(90 + stats["yaw_deg"]))
    center = np.r_[stats["center_xy_mm"], 0.0]
    local = (result.mesh.vertices - center) @ R
    stats["dimensions_mm"] = np.ptp(local, axis=0).tolist()
    shape = stats["shape_mm"]
    stats["wheelbase_mm"] = shape["rear_axle"] - shape["front_axle"]
    eyes = (np.array([c.eye for c in cameras]) - center) @ R
    eyes /= np.linalg.norm(eyes, axis=1, keepdims=True)
    stats["elevation_deg"] = np.degrees(np.arcsin(eyes[:, 2].clip(-1, 1))).round(2).tolist()
    if stats["opening_candidate"] and stats["opening_depth_mm"] is None:
        report["warnings"].append(
            "荷台の候補はありますが、奥行きを確認できず凹みの追加を見送りました。"
        )
    if np.max(abs(eyes[:, 1])) < 0.84:
        report["warnings"].append(
            "低い位置の側面が不足しています。車輪の直径と軸間距離は参考値です。"
        )
    if np.max(eyes[:, 2]) < 0.85:
        report["warnings"].append(
            "上からの写真が不足しています。幅と前後の絞り込みを確認してください。"
        )
    if any(len(c.tags) < 2 for c in cameras):
        report["warnings"].append(
            "マーカー1個で位置を推定した写真があります。輪郭の重なりを確認してください。"
        )
    if min(report["mask_iou_pct"]) < 88:
        worst = int(np.argmin(report["mask_iou_pct"]))
        report.update(
            status="retake",
            message=f"{worst + 1}枚目の輪郭にずれがあります。車の向き、紙の影と背景を確認してください。",
        )
