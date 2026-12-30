"""Shared interface. The target selects its capture protocol, priors and solver."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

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
        frozenset("length limit force parallel fixed flexible".split()),
        car.estimate,
    ),
    "objects": Profile(
        "一般物体",
        SHOTS,
        RIGID,
        frozenset("length limit force axis mode wall bottom".split()),
        objects.estimate,
    ),
    "figure": Profile(
        "人物", LABELS, STANDING, frozenset("views height stature legacy_order".split()), fit_person
    ),
}


def reconstruct(target, source, **options) -> Result:
    """Accept a directory, ordered encoded images or a lazy byte source."""
    if target not in PROFILES:
        raise ValueError("復元対象を選択してください。")
    profile = PROFILES[target]
    if options.keys() - profile.options:
        raise ValueError("選んだ対象に使えない設定があります。")
    if isinstance(source, (str, Path)):
        source = folder_source(source, numbered=target == "figure")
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
    details = []
    result = profile.fit(reader(source, profile.mask, details), **options)
    if target != "figure":
        result.report["mask_iou_pct"] = reproject(result)
        refine_rigid(result, target, options)
    result.report["segmentation"] = details
    result.write_report()
    return result
