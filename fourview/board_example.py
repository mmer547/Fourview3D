"""Synthetic photographs of a stepped block for the local demo and regression tests."""

from itertools import product

import cv2 as cv
import numpy as np

from .geometry import camera
from .markers import DICTIONARY, LOCATIONS, corners

ALL_IDS = range(len(LOCATIONS))


def render(i, *, ids=ALL_IDS, flipped=False, vehicle=False):
    # The stepped block is 48 x 34 x 42 mm. Keep its construction independent
    # of the reconstruction code, which only receives the encoded pixels.
    yaw, pitch = [(0, 27), (90, 24), (180, 33), (-90, 20), (44, 63)][i]
    if vehicle:
        yaw, pitch = [(0, 15), (90, 13), (90, 89), (-135, 34), (45, 61)][i]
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

    if vehicle:
        rgb = vehicle_scene(image, project, R)
        return cv.imencode(".png", cv.GaussianBlur(rgb, (3, 3), 0.6)[:, :, ::-1])[1].tobytes()

    parts = [((-24, 24), (-17, 17), (0, 12)), ((-16, 8), (-17, 17), (12, 42))]
    for j, part in enumerate(parts):
        xyz = np.array(list(product(*part)), float)
        if flipped:
            xyz = xyz * [-1, 1, -1] + [4, -3, 42]
        hull = cv.convexHull(np.rint(project(xyz)).astype(np.int32))
        cv.fillConvexPoly(image, hull, 35 + j * 22)
    image = cv.GaussianBlur(image, (3, 3), 0.6)
    return cv.imencode(".png", image)[1].tobytes()


def vehicle_scene(paper, project, R):
    """An independent, asymmetric 68 mm test car in a slightly rotated placement."""
    import trimesh

    from .geometry import rot
    from .native import rasterize

    def hull(sections):
        points = [[x, y, z] for x, width, z in sections for y in (-width, width)]
        return trimesh.convex.convex_hull(points)

    body = hull(
        [
            (-34, 11, 4),
            (34, 11, 4),
            (-34, 11, 10),
            (34, 11, 13),
            (-28, 14, 3.5),
            (28, 14, 3.5),
            (-24, 14, 13),
            (24, 14, 14),
        ]
    )
    cab = hull([(-19, 12.8, 11), (29, 12.8, 11), (-6, 10, 23), (15, 10, 23), (22, 11.5, 20)])
    parts = [(body, [210, 49, 55]), (cab, [42, 66, 92])]
    for x, y in product((-21, 21), (-11.6, 11.6)):
        for radius, length, color in [(5.8, 5.6, [32, 36, 41]), (3.1, 5.8, [154, 163, 173])]:
            wheel = trimesh.creation.cylinder(radius, length, sections=48)
            wheel.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
            wheel.apply_translation([x, y, 5.8])
            parts.append((wheel, color))
    rgb = cv.cvtColor(paper, cv.COLOR_GRAY2RGB)
    depth = np.full(paper.shape, -np.inf)
    for part, color in parts:
        xyz = part.vertices.copy()
        xyz[:, :2] = xyz[:, :2] @ rot(np.radians(93)).T + [1, -1]
        part.vertices = xyz
        z, face = rasterize(part, project(xyz), paper.shape, 1 / (300 - xyz @ R[2]))
        live = (face >= 0) & (z > depth)
        depth[live] = z[live]
        light = 0.78 + 0.24 * (part.face_normals[face[live]] @ [-0.3, -0.4, 0.8])
        rgb[live] = np.clip(light[:, None] * color, 0, 255)
    return rgb
