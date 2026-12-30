"""Capture settings and a single image-to-silhouette path for all models."""

import io
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from skimage.measure import find_contours

from .background import backdrop, salient
from .outline import contrast_mask, fair, uniform

cv.setNumThreads(1)
IDS = [0, 2, 3, 6, 15]
SHOTS = ["正面", "左側面", "真上", "右後方 32°", "左前方 62°"]
NAMES = ["front", "side", "top", "rear_right", "front_left"]
SCHEDULE = [0, 90, 225, 135, 270]
LABELS = ["正面", "本人の左側面", "本人の右斜め後ろ", "本人の左斜め後ろ", "本人の右側面"]
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class MaskPolicy:
    max_pixels: int = 30_000_000
    long_side: int = 1800
    min_side: int = 80
    alpha: int = 100
    adaptive: bool = False
    min_area: float = 0.008
    max_area: float = 0.86
    min_height: int = 1
    aspect: tuple = (0.0, float("inf"))
    min_pixels: int = 1
    hint: str = "対象の全体が写るように余白を確保し、背景を単色か透明にしてください。"


RIGID = MaskPolicy()
STANDING = MaskPolicy(
    52_000_000,
    1600,
    100,
    64,
    True,
    0.0,
    1.0,
    160,
    (0.085, 1.08),
    1200,
    "1人の頭から靴底までを余白付きで撮り、単色背景か透過PNGを使ってください。",
)


def border_samples(rgb, valid, roll, corners_twice):
    if corners_twice and not roll:
        return np.vstack([a.reshape(-1, 3) for a in (rgb[:4], rgb[-4:], rgb[:, :4], rgb[:, -4:])])
    border = np.zeros_like(valid)
    border[:4] = border[-4:] = border[:, :4] = border[:, -4:] = True
    edge = rgb[border & valid]
    if roll and len(edge) < 20:
        outside = ~ndimage.binary_fill_holes(valid)
        moat = cv.dilate(outside.astype("uint8"), np.ones((5, 5), np.uint8))
        edge = rgb[valid & moat.astype(bool)]
    return edge


def foreground(rgb, valid, roll, policy, diagnostics=None):
    def record(mask, method):
        if diagnostics is not None:
            diagnostics["method"] = method
        return mask & valid

    edges = border_samples(rgb, valid, roll, policy.adaptive)
    if not len(edges):
        return record(valid, "interior")
    color = np.median(edges, axis=0)
    noise = np.percentile(np.linalg.norm(edges - color, axis=1), 80)
    if color[1] - max(color[0], color[2]) > 80 and noise < 35:
        excess = rgb[:, :, 1].astype(float) - np.maximum(rgb[:, :, 0], rgb[:, :, 2])
        return record(excess < 80, "chroma")
    if noise > 16:
        mask = backdrop(rgb, valid) if not roll else None
        if mask is not None and mask.any() and not (mask[[0, -1]].any() or mask[:, [0, -1]].any()):
            return record(mask, "gradient")
        return record(salient(rgb), "u2netp")
    delta = np.linalg.norm(rgb.astype("f") - color, axis=2)
    limit = np.clip(noise + 26, 32, 80) if policy.adaptive else 42
    return record(contrast_mask(delta, limit), "solid")


def read_pixels(data, roll=0, *, policy=RIGID):
    """Decode and orient once, before either board or plain-background segmentation."""
    try:
        with Image.open(io.BytesIO(data)) as src:
            if src.width * src.height > policy.max_pixels:
                raise ValueError("画像が大きすぎます。縮小してください。")
            im = ImageOps.exif_transpose(src).convert("RGBA")
            im.thumbnail((policy.long_side, policy.long_side))
            alpha = im.getextrema()[3][0] < policy.alpha
            if roll:
                im = im.rotate(roll, Image.Resampling.BICUBIC, expand=True)
            a = np.array(im)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("写真を開けません。JPEG・PNG・WebPをご使用ください。") from exc
    rgb = np.ascontiguousarray(a[:, :, :3])
    if min(rgb.shape[:2]) < policy.min_side:
        raise ValueError("解像度が不足しています。")
    valid = a[:, :, 3] >= 128
    return rgb, valid if alpha else None


def decode(data, roll=0, *, policy=RIGID, diagnostics=None):
    rgb, opacity = read_pixels(data, roll, policy=policy)
    alpha = opacity is not None
    valid = opacity if alpha else np.ones(rgb.shape[:2], bool)
    if diagnostics is not None and alpha:
        diagnostics["method"] = "alpha"
    mask = valid if alpha else foreground(rgb, valid, roll, policy, diagnostics)
    count, indices, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
    if count < 2:
        raise ValueError(policy.hint)
    idx = 1 + np.argmax(stats[1:, 4])
    mask = indices == idx
    _, _, w, h, pixels = stats[idx]
    if (
        not policy.min_area <= pixels / mask.size <= policy.max_area
        or h < policy.min_height
        or pixels < policy.min_pixels
        or not policy.aspect[0] <= w / h <= policy.aspect[1]
        or mask[:, [0, -1]].any()
        or mask[[0, -1]].any()
    ):
        raise ValueError(policy.hint)
    return rgb, mask.astype("uint8")


class ViewGeometry:
    """Image geometry in pixel centres. The shared outer contour is in x,y order."""

    def __init__(self, image, base):
        self.image = image
        self.rgb, self.mask = image
        self.base = base
        self.dim = max(self.mask.shape)
        self.c = self.principal = (np.array(self.mask.shape[::-1]) - 1) * 0.5
        self.contours = sorted(find_contours(self.mask, 0.5), key=len, reverse=True)
        if not self.contours:
            raise ValueError("輪郭がありません。")
        self.outline = self.contours[0][:, ::-1]

    def sample(self, n):
        q = self.outline
        return uniform(fair(q), n)


def folder_source(folder, *, numbered=False):
    """Resolve a single naming convention. Never mix previous captures by accident."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError("写真のフォルダーを指定してください。")
    files = {}
    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            files.setdefault(path.stem, []).append(path)
    if numbered or "0" in files:
        names = list(map(str, range(5)))
    elif NAMES[0] in files:
        names = NAMES
    else:
        names = [f"{i:02}" for i in IDS]

    def read(i):
        paths = files.get(names[i], [])
        if len(paths) > 1:
            raise ValueError(f"{names[i]} の写真が重複しています。")
        return paths[0].read_bytes() if paths else None

    return read


def reader(source, policy=RIGID, diagnostics=None):
    """Decode on demand. Extra photographs must not influence an earlier stop."""
    cache = {}

    def read(i):
        if i not in cache:
            blob = source(i)
            info = {"view": i + 1}
            cache[i] = decode(blob, policy=policy, diagnostics=info) if blob is not None else None
            if diagnostics is not None and blob is not None:
                info["foreground_pct"] = round(float(100 * cache[i][1].mean()), 3)
                diagnostics.append(info)
        return cache[i]

    return read


def required(read, n, labels=SHOTS):
    result = []
    for i in range(n):
        im = read(i)
        if im is None:
            raise ValueError(f"{i + 1}枚目（{labels[i]}）の写真が必要です。")
        result.append(im)
    return result
