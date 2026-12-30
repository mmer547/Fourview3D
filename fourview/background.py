"""Estimate a smooth backdrop, or segment clutter locally using a salient-object model."""

import hashlib
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from .outline import contrast_mask


MODEL_PATH = Path(__file__).with_name("weights") / "u2netp.onnx"


def validate_model(path):
    data = path.read_bytes() if path.is_file() else b""
    if (
        hashlib.sha256(data).hexdigest()
        != "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"
    ):
        raise ValueError(
            "複雑な背景には追加モデルが必要です。単色背景か透過PNGを使うか、READMEの手順でモデルを確認してください。"
        )
    return data


@lru_cache(maxsize=1)
def session():
    data = validate_model(MODEL_PATH)
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ValueError("複雑な背景にはonnxruntimeが必要です。透過PNGも使用できます。") from exc
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])


def predict(image):
    model = session()
    x = np.asarray(image.resize((320, 320), Image.Resampling.LANCZOS), np.float32) / 255
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype("f")
    p = model.run([model.get_outputs()[0].name], {model.get_inputs()[0].name: x})[0].squeeze()
    return np.array(Image.fromarray(p).resize(image.size))


def choose(p):
    n, index, stats, centers = cv.connectedComponentsWithStats(np.uint8(p > 0.5))
    if n < 2:
        return None
    delta = centers[1:] / p.shape[::-1] - 0.5
    score = stats[1:, 4] * np.exp(-12 * (delta**2).sum(axis=1))
    return index == 1 + np.argmax(score)


def salient(rgb):
    image = Image.fromarray(rgb)
    p = predict(image)
    main = choose(p)
    if main is None:
        return np.zeros(p.shape, bool)
    x, y, w, h = cv.boundingRect(main.astype("uint8"))
    pad = int(0.19 * max(w, h))
    box = (
        max(0, x - pad),
        max(0, y - pad),
        min(image.width, x + w + pad),
        min(image.height, y + h + pad),
    )
    a, b, c, d = box
    # Limit the second observation to a crop, without requiring another shot.
    if (c - a) * (d - b) < 0.98 * p.size:
        q = predict(image.crop(box))
        p[b:d, a:c] = 0.25 * p[b:d, a:c] + 0.75 * q
    result = choose(p)
    return result if result is not None else main


def backdrop(rgb, valid):
    """Robust per-channel bilinear fit using the four image borders only."""
    h, w = valid.shape
    edge = np.zeros_like(valid)
    edge[:4] = edge[-4:] = edge[:, :4] = edge[:, -4:] = True
    i, j = np.nonzero(edge & valid)
    if len(i) < 24:
        return None
    x = np.linspace(-1, 1, w, dtype="f")
    y = np.linspace(-1, 1, h, dtype="f")
    basis = np.column_stack([np.ones(len(i)), x[j], y[i], x[j] * y[i]])
    target = rgb[i, j].astype("f")
    good = np.ones(len(i), bool)
    for _ in range(3):
        co, _, rank, _ = np.linalg.lstsq(basis[good], target[good], rcond=None)
        if rank < 4:
            return None
        err = np.linalg.norm(target - basis @ co, axis=1)
        good = err < max(9, np.median(err) * 2.8)
    if np.percentile(err, 90) > 21:
        return None
    a, b, c, d = co.astype("f")
    model = (a + x[:, None] * b) + y[:, None, None] * (c + x[:, None] * d)
    residual = rgb - model
    delta = np.linalg.norm(residual, axis=2)
    chroma = np.linalg.norm(residual - residual.mean(axis=2, keepdims=True), axis=2)
    # Shadows mostly change luminance. Rescue faint coloured regions without
    # promoting JPEG ringing beside an already high-contrast boundary.
    threshold = np.clip(np.percentile(err, 97) + 26, 34, 54)
    weak = (delta <= threshold) & (chroma * 2.6 > threshold)
    interior = cv.erode(weak.astype("uint8"), np.ones((3, 3), np.uint8))
    if np.count_nonzero(interior) > max(8, delta.size * 0.00015):
        delta = np.maximum(delta, np.minimum(threshold * 1.5, chroma * 2.6))
    return contrast_mask(delta, threshold)
