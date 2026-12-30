"""Mechanical part regressions. No reference dimensions enter the edge solver."""

import unittest
from itertools import product

import cv2 as cv
import numpy as np
import trimesh

from fourview import Result, edge_fit, edges, reconstruct
from fourview.diagnostics import reproject
from fourview.geometry import camera
from fourview.markers import Camera
from fourview.mesh import verify


def enclosure():
    # Off-centre slot and square on different faces. No repeating elements.
    size = np.array([52.0, 30.0, 36.0])
    m = trimesh.creation.box(size)
    m.apply_translation([0, 0, 18])
    images = []
    poses = []
    for index, yaw in enumerate([0, 90, 180, -90]):
        R = np.diag([1, 1, -1]) @ camera(yaw, 14)
        c = Camera((480, 640), {}, 870, R, np.array([0, 0, 190]) - R[:, 2] * 18, 0, True)
        mask = np.zeros(c.shape, np.uint8)

        def poly(points, c=c):
            return cv.convexHull(np.rint(c.project(points)).astype("i"))

        cv.fillConvexPoly(mask, poly(m.vertices), 1)
        rgb = np.where(mask > 0, 64, 226).astype(np.uint8)
        if index == 0:
            cv.fillConvexPoly(rgb, poly(list(product([-18, 2], [-15], [18, 25]))), 9)
        if index == 1:
            cv.fillConvexPoly(rgb, poly(list(product([26], [-6, 4], [10, 20]))), 5)
        images.append((cv.cvtColor(rgb, cv.COLOR_GRAY2RGB), mask))
        poses.append(c.pose())
    r = Result(m, {"status": "inspect", "pose": poses}, images)
    r.report["mask_iou_pct"] = reproject(r)
    return r


class EdgeTests(unittest.TestCase):
    def test_enclosure(self):
        for hollow in (False, True):
            r = enclosure()
            edge_fit.fit(r, hollow=hollow)
            stage = r.report["edges"]
            self.assertTrue(stage["applied"], stage)
            self.assertEqual(stage["shape"], "box")
            self.assertEqual(len(stage["openings"]), 2)
            self.assertEqual(r.mesh.euler_number, 0 if hollow else 2)
            verify(r.mesh)
            points = sorted(stage["openings"], key=lambda k: k["view"])
            np.testing.assert_allclose(points[0]["center_mm"], [-8, -15, 21.5], atol=0.6)
            np.testing.assert_allclose(points[1]["center_mm"], [26, -1, 15], atol=0.6)
            self.assertIn("edges/0.jpg", r.files)

    def test_reject_unmarked_surface(self):
        r = enclosure()
        original = r.stl
        for rgb, mask in r.views:
            rgb[mask > 0] = 51
        edge_fit.fit(r)
        self.assertFalse(r.report["edges"]["applied"])
        self.assertEqual(original, r.stl)

    def test_reject_open_shadow(self):
        rgb = np.full((250, 260, 3), 54, np.uint8)
        mask = np.ones(rgb.shape[:2], np.uint8)
        rgb[40:160, :100] = 4
        self.assertFalse(edges.outlines(rgb, mask))

    def test_incompatible_options(self):
        with self.assertRaisesRegex(ValueError, "内部エッジ"):
            reconstruct("board", [b""] * 3, edges=False, hollow=True)


if __name__ == "__main__":
    unittest.main()
