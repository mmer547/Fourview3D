"""Compare the fitted projection and each foreground mask at the image resolution."""

import cv2 as cv
import numpy as np

from .geometry import pinhole
from .native import mask_overlap, rasterize


def compare(files, i, rgb, mask, visible):
    files[f"mask/{i}.png"] = cv.imencode(".png", mask * 255)[1].tobytes()
    # Preserve the background only in figure diagnostics, as in earlier releases.
    preview = rgb.copy()
    for region, color in [(mask, (30, 200, 230)), (visible, (252, 164, 37))]:
        contours, _ = cv.findContours(region.astype("uint8"), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(preview, contours, -1, color, max(1, max(mask.shape) // 440))
    files[f"check/{i}.jpg"] = cv.imencode(".jpg", preview[:, :, ::-1])[1].tobytes()
    return round(mask_overlap(visible, mask, 100), 3)


def reproject(result):
    scores = []
    for i, ((rgb, mask), pose) in enumerate(zip(result.views, result.report["pose"], strict=True)):
        center = (np.array(mask.shape[::-1]) - 1) * 0.5
        focal = pose["focal_px"]
        uv = pinhole(
            result.mesh.vertices,
            np.asarray(pose["rotation"]),
            pose["px_per_mm"],
            np.asarray(pose["center_px"]) - center,
            center,
            1 / focal if focal else 0.0,
        )
        _, idx = rasterize(result.mesh, uv, mask.shape)
        foreground = np.where(mask[:, :, None] > 0, rgb, np.uint8(230))
        scores.append(compare(result.files, i, foreground, mask, idx >= 0))
    return scores
