"""Fourview Figure • reproducible local pipeline."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..capture import SCHEDULE
from ..mesh import stl_check
from ..refine import articulated, record, solve
from ..result import Result
from .appearance import diagnostics, glb, paint
from .body import normalized, surface
from .pose import Fitter
from .skeleton import warp


def build(data, height=120, stature=1700, angles=None):
    if not (70 <= height <= 300 and 1200 <= stature <= 2300):
        raise ValueError("フィギュア全高と靴込み身長を確認してください。")
    if len(data) not in (3, 4, 5):
        raise ValueError("3〜5枚を指定してください。")
    angles = angles or SCHEDULE[: len(data)]
    f = Fitter(data, angles).fit()
    bare = surface(f)
    bases = [o.base for o in f.obs]
    original = articulated(f.cams, f.obs, f.k)
    residual_px = [e * o.h for e, o in zip(f.stats, f.obs, strict=True)]
    field, poses, meta = solve(
        bare,
        data,
        original,
        bases,
        "figure",
        None,
        None,
        lambda j, v: warp(v, f.cams[j, 6:]),
        stable=max(residual_px) <= 0.5,
    )
    meta["initial_rms_px"] = residual_px
    if field.active:
        bare.vertices = field(bare.vertices)
    if meta["iteration"]:
        for p, base, c in zip(f.cams, bases, poses, strict=True):
            p[:3] = Rotation.from_matrix(c.R @ base.T).as_euler("xyz")
            p[3] = np.log(c.m)
            p[4:6] = c.offset
        f.k = f.obs[0].dim / poses[0].f
    actual, center, ratio = normalized(bare, stature)
    files, quality = diagnostics(f, bare, ratio)
    worst = int(np.argmin(quality))
    if min(quality) < 70 or np.mean(quality) < 80:
        raise ValueError(
            f"{worst + 1}枚目の輪郭が合いません。方向・姿勢と背景を確認して撮り直してください。"
        )
    files["body.stl"], _ = stl_check(actual)
    shape = surface(f, step=4.6, plate=True)
    if field.active:
        # Leave the support plate flat and blend into the adjusted feet.
        v = shape.vertices
        shape.vertices = v + (field(v) - v) * np.clip((v[:, 2:3] + 838) / 45, 0, 1)
    printed, origin, small = normalized(shape, height, True)
    files["figure.stl"], test = stl_check(printed)
    rgba = paint(f, shape)
    files["figure.glb"] = glb(printed, rgba)
    # The bottom support polygon is convex. Check the projection of a uniform-density centre of mass.
    from scipy.spatial import ConvexHull

    footpoints = test.vertices[test.vertices[:, 2] < 0.001, :2]
    hull = ConvexHull(footpoints)
    margin = -np.max(hull.equations[:, :2] @ test.center_mass[:2] + hull.equations[:, 2])
    if margin < 0 or test.bounds[0, 2] < -0.001:
        raise ValueError("台座が不安定です。姿勢を確認してください。")
    warnings = []
    if min(quality) < 92:
        warnings.append(f"{worst + 1}枚目の輪郭を確認してください。")
    if max(np.abs(f.cams[:, 6:]).ravel()) > 75:
        warnings.append("姿勢の差が大きいため、腕の重なりに注意してください。")
    if len(data) == 3:
        warnings.append("背面と右側の見えない部分は補間されます。")

    def joint(tag):
        pt = f.nodes[tag][:3]
        return field(pt[None])[0] if field.active else pt

    report = dict(
        pose=[
            record(c.normalized(center, ratio), view, base)
            for c, view, base in zip(poses, data, bases, strict=True)
        ],
        refinement=meta,
        views=len(data),
        azimuths=angles,
        scale_height_mm=stature,
        mask_iou_pct=quality,
        silhouette_rms_pct=np.round(100 * np.array(f.stats), 4).tolist(),
        direct_texture_pct=rgba["coverage"],
        export=dict(
            stl_units="mm",
            size_mm=np.round(test.extents, 3).tolist(),
            triangles=len(test.faces),
            watertight=bool(test.is_watertight),
            shells=int(test.body_count),
            winding=bool(test.is_winding_consistent),
            volume_cm3=round(test.volume / 1000, 3),
            support_margin_mm=round(float(margin), 3),
        ),
        joints_body_mm={
            k: np.round((joint(tag) - center) * ratio, 3).tolist() for k, tag in f.body.joints.items()
        },
        joints_figure_mm={
            k: np.round((joint(tag) - origin) * small, 3).tolist() for k, tag in f.body.joints.items()
        },
        pose_offsets_mm=np.round(f.cams[:, 6:] * ratio, 2).tolist(),
        focal_to_long_side=round(1.0 / f.k, 5),
        warnings=warnings,
        status="inspect",
        depth="model-derived, camera axis mm, 0=background",
    )
    files["READ-ME.txt"] = (
        "造形用 figure.stl は台座込み・mmです。顔、手指、服の細部は簡略化されています。造形前にサポート材と最小肉厚を確認してください。\n"
        "色付き figure.glb は m、Y軸が上です。body.stl は指定した靴込み身長で台座なし、中心が原点です。\n"
        "mask は入力から抽出した輪郭、check は推定輪郭を橙色で重ねた画像、depth は復元面から計算した光軸方向の奥行き（16bit PNG、mm、背景0）です。\n"
        "report.json の輪郭一致度は2Dの値です。体積の復元精度は不明です。ZIPには本人画像が含まれます。取り扱いに注意してください。\n"
    ).encode()
    return Result(printed, report, data, files, rgba["rgb"])
