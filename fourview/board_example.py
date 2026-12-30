"""Synthetic photographs of a stepped block for the local demo and regression tests."""

from itertools import product

import cv2 as cv
import numpy as np

from .geometry import camera
from .markers import DICTIONARY, LOCATIONS, corners

ALL_IDS = range(len(LOCATIONS))


def render(i, *, ids=ALL_IDS, flipped=False):
    # The stepped block is 48 x 34 x 42 mm. Keep its construction independent
    # of the reconstruction code, which only receives the encoded pixels.
    yaw, pitch = [(0, 27), (90, 24), (180, 33), (-90, 20), (44, 63)][i]
    R = camera(yaw, pitch)

    def project(points):
        q = np.array(points) @ R.T
        return [479.5, 359.5] + 1000 * q[:, :2] / (300 - q[:, 2:])

    image = np.full((720, 960), 238, np.uint8)
    square = np.array([[0, 0], [180, 0], [180, 180], [0, 180]], np.float32)
    for index in ids:
        uv = project(np.c_[corners(index), np.zeros(4)])
        transform = cv.getPerspectiveTransform(square - 0.5, uv.astype(np.float32))
        marker = cv.aruco.generateImageMarker(DICTIONARY, index, 180)
        layer = cv.warpPerspective(marker, transform, image.shape[::-1], borderValue=255)
        np.minimum(image, layer, out=image)

    parts = [((-24, 24), (-17, 17), (0, 12)), ((-16, 8), (-17, 17), (12, 42))]
    for j, part in enumerate(parts):
        xyz = np.array(list(product(*part)), float)
        if flipped:
            xyz = xyz * [-1, 1, -1] + [4, -3, 42]
        hull = cv.convexHull(np.rint(project(xyz)).astype(np.int32))
        cv.fillConvexPoly(image, hull, 35 + j * 22)
    image = cv.GaussianBlur(image, (3, 3), 0.6)
    return cv.imencode(".png", image)[1].tobytes()
