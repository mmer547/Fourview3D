"""Independent camera and silhouette checks for the optional vehicle constraint."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
import trimesh

from fourview import calibrated, reconstruct
from fourview.__main__ import main
from fourview.board_example import render
from fourview.geometry import camera
from fourview.markers import DICTIONARY, Camera, corners
from fourview.mesh import verify
from fourview.metric import partial_ink
from fourview.models import board_car, car


class GeometryTests(unittest.TestCase):
    def test_pinhole_derivatives(self):
        rng = np.random.default_rng(3)
        R = camera(29, 46) * np.array([[1], [1], [-1]])
        cam = Camera((480, 640), {}, 815.0, R, np.array([-2.0, 4.0, 212.0]), 0.2, True)

        def model(x):
            p, B, _ = board_car.model(x[:-4])
            q, D = calibrated.place(p, B, x[-4:])
            xy, J = calibrated.project(cam, q, D)
            np.testing.assert_allclose(xy, cam.project(q), atol=1.0e-8)
            return xy, J

        for count in [0, 4, 8]:
            x = np.r_[
                (car.LOW + car.HIGH) / 2, rng.uniform(-0.12, 0.12, count), 1.05, 1.54, -2.0, 1.0
            ]
            _, jac = model(x)
            for _ in range(3):
                direction = rng.normal(size=len(x))
                delta = 1e-6 * direction
                d = (model(x + delta)[0] - model(x - delta)[0]) / 2.0e-6
                np.testing.assert_allclose(jac @ direction, d, atol=2.0e-6)

    def test_distance_gradient(self):
        y, x = np.indices((8, 9))
        field = 2 * x - y
        xy = np.array([[2.5, 3.25], [0.2, 5.1], [10.0, 0.5]])
        jac = np.repeat(np.eye(2)[None], len(xy), axis=0)
        e, J = calibrated.overflow(xy, jac, field, 0.5)
        np.testing.assert_allclose(e, [1.25, 0, 17])
        np.testing.assert_allclose(J, [[2, -1], [0, 0], [1, -1]])

    def test_partial_marker(self):
        cam = Camera(
            (420, 600),
            {},
            600.0,
            np.diag([1.0, -1.0, -1.0]),
            np.array([0.0, 0.0, 300.0]),
            0.1,
            True,
        )
        image = np.full(cam.shape, 236, np.uint8)
        i = 5
        xy = cam.project(np.c_[corners(i), np.zeros(4)])
        x, y = np.rint(xy[0]).astype(int)
        image[y : y + 48, x : x + 48] = cv.aruco.generateImageMarker(DICTIONARY, i, 48)
        image[y : y + 10, x : x + 19] = 105
        mask = partial_ink(image, cam, 236)
        self.assertEqual(mask[y + 4, x + 6], 0)
        self.assertEqual(mask[y + 40, x + 3], 1)
        image[:] = 0
        self.assertFalse(partial_ink(image, cam, 236).any())


class BoardCarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.photos = [render(i, vehicle=True) for i in range(5)]

    def test_shuffled_views_without_length(self):
        result = reconstruct(
            "board", [self.photos[i] for i in [3, 0, 2, 4, 1]], vehicle=True, mixed=False
        )
        report = json.loads(result.files["decision.json"])
        mesh = trimesh.load(io.BytesIO(result.stl), file_type="stl")
        verify(mesh)
        self.assertEqual(result.used, 5)
        self.assertEqual(report["pose"], [f["board_pose"] for f in report["board"]["frames"]])
        self.assertNotIn("edges", report)
        self.assertEqual(report["segmentation"][0]["method"], "board_color")
        self.assertAlmostEqual(mesh.bounds[0, 2], 0, places=4)
        fitted = report["vehicle"]
        np.testing.assert_allclose(fitted["dimensions_mm"], [68.0, 29.0, 23.0], atol=1.8)
        self.assertAlmostEqual(fitted["wheelbase_mm"], 42, delta=1.2)
        self.assertAlmostEqual(fitted["yaw_deg"], 3, delta=1.0)
        self.assertGreater(min(report["mask_iou_pct"]), 93)

    def test_cli_three(self):
        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            folder = Path(d)
            for i, data in enumerate(self.photos[:3]):
                (folder / f"{i}.png").write_bytes(data)
            with patch(
                "sys.argv",
                ["fourview", "board", d, "--vehicle", "--no-mixed", "--out", str(folder / "out")],
            ):
                main()
            report = json.loads((folder / "out" / "decision.json").read_bytes())
            self.assertEqual(report["used"], 3)
            self.assertTrue(64 < report["vehicle"]["dimensions_mm"][0] < 72)

    def test_holdout_isolation(self):
        control = reconstruct("board", self.photos[:3], vehicle=True, mixed=False)
        held = reconstruct("board", self.photos[:4], vehicle=True, holdout_last=True, mixed=False)
        self.assertEqual(held.stl, control.stl)
        self.assertEqual(held.used, 3)
        self.assertEqual(held.report["board"], control.report["board"])
        self.assertEqual(held.report["holdout"]["view"], 4)
        self.assertGreater(held.report["holdout"]["mask_iou_pct"], 90.0)
        self.assertIn("check/holdout.jpg", held.files)
        self.assertIn("mask/holdout.png", held.files)
        with self.assertRaises(ValueError):
            reconstruct("board", self.photos[:3], holdout_last=True)
        with self.assertRaises(ValueError):
            reconstruct("board", self.photos, holdout_last=True, flip_last=True)

    def test_reject_conflict(self):
        for options in [
            dict(flip_last=True),
            dict(hollow=True),
            dict(edges=True),
            dict(color="yes"),
        ]:
            with self.assertRaises(ValueError):
                reconstruct("board", self.photos, vehicle=True, **options)
        with self.assertRaises(ValueError):
            reconstruct("lens", self.photos, vehicle=True)
