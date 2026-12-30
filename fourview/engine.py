"""Shared interface. The target selects its capture protocol, priors and solver."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import completion, edge_fit, metric, mixed
from .capture import (
    LABELS,
    RIGID,
    SHOTS,
    STANDING,
    MaskPolicy,
    folder_source,
    reader,
    required,
)
from .diagnostics import reproject
from .models import car, figure, objects
from .refine import refine_rigid
from .result import Result


@dataclass(frozen=True)
class Profile:
    name: str
    shots: list
    mask: MaskPolicy
    options: frozenset
    fit: Callable[..., Result]


def fit_person(read, *, views=3, stature=1700, height=120, legacy_order=False):
    if views not in (3, 4, 5):
        raise ValueError("人物の写真は3〜5枚です。")
    if legacy_order and views != 5:
        raise ValueError("旧版の順序は5枚用です。")
    data = required(read, views, LABELS)
    if legacy_order:
        data = [data[i] for i in (0, 1, 3, 2, 4)]
    return figure.build(data, height, stature)


PROFILES = {
    "lens": Profile(
        "ミニカー",
        SHOTS,
        RIGID,
        frozenset("length limit force parallel fixed flexible mixed features".split()),
        car.estimate,
    ),
    "objects": Profile(
        "一般物体",
        SHOTS,
        RIGID,
        frozenset("length limit force axis mode wall bottom edges hollow mixed features".split()),
        objects.estimate,
    ),
    "figure": Profile(
        "人物", LABELS, STANDING, frozenset("views height stature legacy_order".split()), fit_person
    ),
    "board": Profile(
        "マーカー",
        ["撮影方向は自由"] * 5,
        RIGID,
        frozenset(
            {
                "flip_last",
                "holdout_last",
                "vehicle",
                "color",
                "edges",
                "hollow",
                "mixed",
                "features",
            }
        ),
        metric.estimate,
    ),
}


def reconstruct(target, source, *, step=False, step_tolerance=0.0, cad=False, **options) -> Result:
    """Accept a directory, ordered encoded images or a lazy byte source."""
    from .step import check_cad, tolerance_mm

    if not isinstance(step, bool):
        raise ValueError("STEPの出力設定を確認してください。")
    tolerance = tolerance_mm(step_tolerance)
    check_cad(cad, tolerance)
    if tolerance and not step:
        raise ValueError("簡略化量を指定する場合はSTEP出力を有効にしてください。")
    if target not in PROFILES:
        raise ValueError("復元対象を選択してください。")
    profile = PROFILES[target]
    if options.keys() - profile.options:
        raise ValueError("選んだ対象に使えない設定があります。")
    if isinstance(source, (str, Path)):
        source = folder_source(source, numbered=target in ("figure", "board"))
    elif isinstance(source, (tuple, list)):
        if not 3 <= len(source) <= 5:
            raise ValueError("3〜5枚の写真を指定してください。")
        data = source

        def source(i):
            return data[i] if i < len(data) else None

        if target == "figure":
            options.setdefault("views", len(data))
    if not callable(source):
        raise ValueError("画像の指定を確認してください。")
    holdout = options.pop("holdout_last", False)
    if not isinstance(holdout, bool) or (holdout and options.get("flip_last")):
        raise ValueError("最後の写真を底面と検証用に同時指定できません。")
    if holdout:
        source, reserved = metric.split_holdout(source)
    vehicle = options.pop("vehicle", False)
    if not isinstance(vehicle, bool) or not isinstance(options.get("color", False), bool):
        raise ValueError("マーカー撮影の設定を確認してください。")
    if vehicle and any(options.get(k, False) for k in ("flip_last", "edges", "hollow")):
        raise ValueError("台紙上のミニカーでは底面反転・開口の補正を解除してください。")
    if vehicle:
        options.setdefault("color", True)
    hollow = options.pop("hollow", False)
    use_edges = options.pop("edges", (target == "board" and not vehicle) or hollow)
    if (
        not isinstance(use_edges, bool)
        or not isinstance(hollow, bool)
        or (hollow and not use_edges)
    ):
        raise ValueError("中空化には内部エッジの復元を有効にしてください。")
    if use_edges and options.get("mode") == "vessel":
        raise ValueError("円筒容器の肉厚と内部エッジ復元は併用できません。")
    compatible = target != "figure" and options.get("mode") != "vessel" and not options.get("fixed")
    use_mixed = options.pop("mixed", compatible and (target != "board" or use_edges or vehicle))
    if not isinstance(use_mixed, bool) or (use_mixed and not compatible):
        raise ValueError("曲面と平面の補正は固定カメラ・肉厚指定では使用できません。")
    use_features = options.pop("features", use_mixed)
    if not isinstance(use_features, bool) or (use_features and not compatible):
        raise ValueError("特徴線の補正設定を確認してください。")
    details = []
    if target == "board":
        # Marker pixels must still be present when we solve the cameras.
        if vehicle:
            from .models import board_car

            cameras, views = metric.capture_board(source, diagnostics=details, **options)
            result = board_car.reconstruct(cameras, views)
        else:
            result = profile.fit(source, diagnostics=details, **options)
    else:
        result = profile.fit(reader(source, profile.mask, details), **options)
    if target != "figure":
        result.report["mask_iou_pct"] = reproject(result)
        if target == "board":
            if min(result.report["mask_iou_pct"]) < 75:
                result.report.update(
                    status="retake", message="輪郭のずれが大きいため、向きと背景を確認してください。"
                )
        else:
            refine_rigid(result, target, options)
    if use_edges:
        edge_fit.fit(result, hollow=hollow, mixed=use_mixed, features=use_features)
        if (
            use_features
            and not result.report["edges"]["applied"]
            and result.report["edges"].get("candidates")
        ):
            edge_fit.fit(result, hollow=hollow, mixed=use_mixed)
        if (
            use_mixed
            and not result.report["edges"]["applied"]
            and result.report["edges"].get("reason")
            in ("unsafe_solid", "unconnected_shell", "projection_mismatch")
        ):
            edge_fit.fit(result, hollow=hollow)
        if not result.report["edges"]["applied"]:
            result.report.setdefault("warnings", []).append(
                "確実な段差と開口を特定できないため、内部エッジの補正を見送りました。"
            )
    if use_mixed:
        axis = (
            0
            if target == "lens"
            else {"longest": None, "x": 0, "y": 1, "z": 2}[options.get("axis", "longest")]
        )
        length = None if target == "board" else options.get("length", 70.0)
        mixed.fit(result, axis=axis, length=length, symmetry=1 if target == "lens" else None)
    if use_features:
        hint = car.recess_hint(result.report) if target == "lens" else None
        completion.fit(result, hint=hint)
    if vehicle:
        board_car.summarize(result, cameras)
    if holdout:
        metric.validate_view(result, reserved, color=options.get("color", False))
    result.report["segmentation"] = details
    if step or cad:
        result.add_step(tolerance, cad=cad)
    else:
        result.write_report()
    return result
