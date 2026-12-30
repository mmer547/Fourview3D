"""Shared optional rigid-object stage: triangulated silhouettes -> edged solids."""

import cv2 as cv
import numpy as np

from . import edges, feature_lines, recess, refine
from .diagnostics import reproject
from .markers import Camera, principal
from .native import mask_overlap, rasterize


def from_pose(record, shape):
    f = record["focal_px"]
    rot = np.diag([1.0, 1.0, -1.0]) @ record["rotation"]
    t = np.r_[np.asarray(record["center_px"]) - principal(shape), f] / record["px_per_mm"]
    return Camera(shape, {}, f, rot, t, 0.0, False)


def box_model(mesh, cameras, rims, hollow, *, images=None):
    """For a planar enclosure cut convex rim polygons on any of the six faces."""
    from manifold3d import CrossSection as Section
    from manifold3d import FillRule, Manifold

    size = mesh.extents
    low, high = mesh.bounds
    frame = edges.Frame(np.zeros(3), np.eye(3), size)
    obj = Manifold.cube(size).translate(low)
    wall = 0.05 * min(size)
    void = Manifold()
    if hollow:
        void = Manifold.cube(size - 2 * wall).translate(low + wall)
    holes = []
    observed_depths = []
    for rim in sorted(rims, key=lambda r: -r.quality):
        normal = rim.axis
        level = mesh.bounds[int(rim.sign > 0), normal]
        a, b = (normal + 1) % 3, (normal + 2) % 3
        q = rim.lift(cameras[rim.image], level)
        poly = q[:, [a, b]]
        if np.any(poly.min(0) < low[[a, b]] + wall * 0.4) or np.any(
            poly.max(0) > high[[a, b]] - wall * 0.4
        ):
            continue
        center = q.mean(0)
        dims = np.ptp(poly, axis=0)
        if any(
            t.axis == normal and t.sign == rim.sign and np.linalg.norm(c - center) < max(dims) * 0.4
            for t, c, _ in holes
        ):
            continue
        if not rim.rectangular and rim.quality < 0.98:
            continue
        cut = Section([poly], FillRule.EvenOdd)
        extension = 2 * wall if hollow else min(min(dims), size[normal] * 0.4)
        if images is not None and not hollow and rim.rectangular:
            c = cameras[rim.image]
            rgb, mask = images[rim.image]
            camera = refine.Camera.from_record(c.pose(), mask.shape)
            basis = np.eye(3)[[a, b, normal]]
            basis[2] *= rim.sign
            evidence = recess.depth_from_edges(
                camera, rgb, center, dims / 2, basis, size[normal] * 0.8
            )
            if evidence:
                extension = evidence["depth_mm"]
                observed_depths.append(dict(view=rim.image + 1, **evidence))
        start = level - (extension if rim.sign > 0 else wall)
        axes = np.eye(3)[:, [a, b, normal]]
        void += cut.extrude(extension + wall).transform(np.column_stack((axes, axes[:, 2] * start)))
        holes.append((rim, center, dims))
    if not holes:
        return None
    details = {"shape": "box", "assumed_wall_mm": float(wall) if hollow else None}
    if observed_depths:
        details["measured_profiles"] = observed_depths
    return edges.convert(obj - void, frame), holes, details


def projections(mesh, cameras, views):
    matches = []
    for c, (_, mask) in zip(cameras, views, strict=True):
        if (mesh.vertices @ c.R[2] + c.t[2]).min() <= 1:
            return [0.0]
        _, ids = rasterize(mesh, c.project(mesh.vertices), mask.shape)
        matches.append(mask_overlap(ids >= 0, mask))
    return matches


def adjusted(mesh, cameras, views):
    # Refit registration only: keep planar faces and sharp corners rigid.
    rows = []
    for c, view in zip(cameras, views, strict=True):
        cam = refine.Camera.from_record(c.pose(), c.shape)
        update = refine.improve(
            mesh,
            [view],
            [cam],
            refine.Settings(grid=(2, 2, 2), width=1e-7, angle=0.035, zoom=0.01, iterations=9),
        )
        if update is not None:
            new = update[1][0]
            if np.linalg.norm(new.R - cam.R) < 0.16 and abs(new.m / cam.m - 1) < 0.04:
                cam = new
        rows.append(refine.record(cam, view, np.asarray(c.pose()["rotation"])))
    return rows


def overlay(mesh, camera, rgb, mask, observations):
    """Mark visible creases in cyan and the source opening contours in amber."""
    image = np.where(mask[:, :, None] > 0, rgb, np.uint8(225))
    points = mesh.vertices @ camera.R.T + camera.t
    _, face = rasterize(mesh, camera.project(mesh.vertices), mask.shape, 1 / points[:, 2])
    crease = np.zeros_like(mask)
    for axis in [0, 1]:
        a, b = (face[:-1], face[1:]) if axis == 0 else (face[:, :-1], face[:, 1:])
        pixels = (a >= 0) & (b >= 0) & (a != b)
        cosine = np.sum(mesh.face_normals[a[pixels]] * mesh.face_normals[b[pixels]], axis=1)
        region = crease[:-1] if axis == 0 else crease[:, :-1]
        region[pixels] = cosine < 0.9
    image[cv.dilate(crease, np.ones((2, 2), np.uint8)) > 0] = (45, 209, 229)
    for rim in observations:
        pts = np.rint(rim.polygon).astype("int32")
        cv.polylines(image, [pts], True, (255, 179, 57), max(1, max(mask.shape) // 620), cv.LINE_AA)
    return cv.imencode(".jpg", image[:, :, ::-1])[1].tobytes()


def propose(mesh, cameras, views, rims, hollow, *, mixed=False, features=False):
    refined = feature_lines.adjusted_rims(rims, views) if features else rims
    changed = {
        id(b)
        for a, b in zip(rims, refined, strict=True)
        if not np.array_equal(a.polygon, b.polygon)
    }

    def annotate(candidate):
        if features:
            candidate[2]["paired_rims"] = sum(id(h[0]) in changed for h in candidate[1])
        return candidate

    def pictures(frame):
        return [
            edges.Photo(k, c, frame, cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), mask.astype("uint8") * 255)
            for k, (c, (rgb, mask)) in enumerate(zip(cameras, views, strict=True))
        ]

    # The view carrying the largest total planar support defines the local
    # axes. No scene names, file order or object dimensions enter the fit.
    for i in sorted(
        range(len(views)),
        key=lambda k: -sum(cv.contourArea(r.polygon.astype("f")) for r in rims if r.image == k),
    ):
        group = [r for r in rims if r.image == i and r.axis != 2 and r.rectangular]
        if len(group) < 2:
            continue
        frame = edges.Frame.for_face(mesh, group[0].axis, group[0].sign)
        photos = pictures(frame)
        parts = edges.measure_parts(frame, photos, group)
        if parts is None:
            continue
        if features:
            parts = feature_lines.adjust_parts(frame, photos, rims, refined, parts)
        candidate = edges.solid_model(frame, photos, refined, parts, hollow, mixed=mixed)
        if candidate is not None:
            scores = projections(candidate[0], cameras, views)
            if min(scores) > 0.68 and np.mean(scores) > 0.81:
                return annotate(candidate)
    if not rims and not hollow:
        proposals = []
        for axis in (0, 1):
            for sign in (-1, 1):
                frame = edges.Frame.for_face(mesh, axis, sign)
                photos = pictures(frame)
                for candidate in edges.steps(photos):
                    scores = projections(candidate[0], cameras, views)
                    if min(scores) > 0.94 and np.mean(scores) > 0.97:
                        proposals.append((np.mean(scores), candidate))
        return max(proposals, key=lambda p: p[0])[1] if proposals else None
    candidate = box_model(mesh, cameras, refined, hollow, images=views if features else None)
    if candidate is not None:
        scores = projections(candidate[0], cameras, views)
        if min(scores) > 0.9 and np.mean(scores) > 0.95:
            return annotate(candidate)
    return None


def fit(result, *, hollow=False, mixed=False, features=False):
    report = result.report
    views = result.views
    stage = {"applied": False, "hollow": hollow, "openings": []}
    report["edges"] = stage
    if any(not p.get("focal_px") for p in report["pose"]):
        stage["reason"] = "projection"
        return
    cams = [from_pose(p, mask.shape) for p, (_, mask) in zip(report["pose"], views, strict=True)]
    rims = edges.detect(cams, views, result.mesh.bounds.mean(0))
    stage["candidates"] = len(rims)
    try:
        candidate = propose(result.mesh, cams, views, rims, hollow, mixed=mixed, features=features)
    except (ValueError, RuntimeError):
        stage["reason"] = "unsafe_solid"
        return
    if candidate is None:
        stage["reason"] = "insufficient_support"
        return
    m, holes, details = candidate
    poses = adjusted(m, cams, views)
    final_cameras = [from_pose(p, c.shape) for p, c in zip(poses, cams, strict=True)]
    scores = projections(m, final_cameras, views)
    if np.mean(scores) < max(0.86, np.mean(report["mask_iou_pct"]) / 100 - 0.045) or min(scores) < 0.77:
        stage["reason"] = "projection_mismatch"
        return
    if m.euler_number != (4 - 2 * len(holes) if hollow else 2):
        stage["reason"] = "unconnected_shell"
        return
    stage.update(
        details, applied=True, before_mask_iou_pct=report["mask_iou_pct"], initial_pose=report["pose"]
    )
    for rim, center, size in holes:
        stage["openings"].append(
            {
                "view": rim.image + 1,
                "axis": "xyz"[rim.axis],
                "sign": rim.sign,
                "center_mm": np.round(center, 3).tolist(),
                "size_mm": np.round(size, 3).tolist(),
                "corners_px": rim.polygon.round(2).tolist(),
            }
        )
    for i, (rgb, mask) in enumerate(views):
        observed = [rim for rim, _, _ in holes if rim.image == i]
        result.files[f"edges/{i}.jpg"] = overlay(m, final_cameras[i], rgb, mask, observed)
    result.mesh = m
    result.files["model.stl"] = m.export(file_type="stl")
    report.update(
        pose=poses, size_mm=m.extents.round(3).tolist(), triangles=len(m.faces), status="inspect"
    )
    if "board" in report:
        report["warnings"] = [
            w for w in report.get("warnings", []) if not w.startswith("輪郭から得た外形")
        ]
    else:
        report["message"] = "面と角を内部エッジから再推定しました。"
    report["mask_iou_pct"] = reproject(result)
    if "mask_iou" in report:
        report["mask_iou"] = [v / 100 for v in report["mask_iou_pct"]]
    if "through_holes" in report:
        report["through_holes"] = int(max(0, 1 - m.euler_number // 2))
    if not holes:
        report.setdefault("warnings", []).append("段差と平面を内部エッジから推定しました。")
        return
    details = (
        "内部は推定した薄肉の空洞です。実際の流路は確認できません。"
        if hollow
        else "開口部の奥行きは仮定です。内部には貫通しません。"
    )
    if stage.get("measured_profiles"):
        count = len(stage["measured_profiles"])
        details = f"{count}か所の深さは壁と底の境界から推定し、残りは仮定しました。内部には貫通しません。"
    report.setdefault("warnings", []).append(f"開口候補を{len(holes)}か所反映しました。{details}")
