"""Shared real-image preprocessing and geometric regressions."""

import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from fourview.background import choose, session
from fourview.capture import RIGID, STANDING, decode, reader
from fourview.geometry import A, intersect_plane, project_view
from fourview.outline import fair, rounded_support, uniform


class PlusTests(unittest.TestCase):
    def test_gradient(self):
        y, x = np.mgrid[:384, :320]
        fg = (abs(x - 160) < 66) & (abs(y - 192) < 125)
        bg = 170 + 60 * x / 320 - 49 * y / 384
        image = np.repeat(bg[:, :, None], 3, 2)
        image[fg] = (28, 30, 51)
        cv.circle(image, (160, 192), 21, (176, 176, 176), -1)
        fg[(x - 160) ** 2 + (y - 192) ** 2 <= 21**2] = False
        data = cv.imencode(".jpg", image.astype("uint8"))[1].tobytes()
        for policy in [RIGID, STANDING]:
            diag = {}
            _, mask = decode(data, policy=policy, diagnostics=diag)
            self.assertEqual(diag["method"], "gradient")
            self.assertGreater((fg & mask).sum() / (fg | mask).sum(), 0.99)
            self.assertEqual(mask[192, 160], 0)

    def test_clutter(self):
        rng = np.random.default_rng(4)
        image = rng.integers(0, 255, (430, 340, 3), dtype=np.uint8)
        data = cv.imencode(".png", image)[1].tobytes()

        def predicted(im):
            w, h = im.size
            p = np.zeros((h, w), np.float32)
            cv.ellipse(p, (w // 2, h // 2), (int(w * 0.22), int(h * 0.35)), 0, 0, 360, 1.0, -1)
            cv.circle(p, (w // 2, h // 2), 21, 0.0, -1)
            return p

        for policy in [RIGID, STANDING]:
            trace = []
            with patch("fourview.background.predict", side_effect=predicted) as model:
                read = reader(lambda i: data if i == 0 else None, policy, trace)
                pair = read(0)
                self.assertIs(pair, read(0))
                self.assertIsNone(read(1))
                self.assertEqual(model.call_count, 2)
                self.assertEqual(pair[1][215, 170], 0)
                self.assertEqual([x["method"] for x in trace], ["u2netp"])
        self.assertIsNone(choose(np.zeros((18, 21), np.float32)))

    def test_missing_model(self):
        session.cache_clear()
        with patch("fourview.background.Path.is_file", return_value=False):
            with self.assertRaisesRegex(ValueError, "透過PNG"):
                session()

    @unittest.skipUnless(
        (Path(__file__).resolve().parents[1] / "fourview/weights/u2netp.onnx").is_file(),
        "Optional u2netp.onnx is not installed",
    )
    def test_weights(self):
        session.cache_clear()
        self.assertEqual(session().get_providers(), ["CPUExecutionProvider"])

    def test_rays(self):
        view = type("View", (), dict(c=np.array([187.0, 201.0]), base=A[3], dim=403))()
        pose = np.array([0.11, -0.15, 0.03, np.log(144), -7.0, 11.0])
        points = np.array([[0.7, -0.6, -0.14], [0.4, 0.12, -0.14], [-0.67, 0.57, -0.14]])
        uv = project_view(points, view, pose, 0.46)
        np.testing.assert_allclose(intersect_plane(uv, view, pose, 0.46, -0.14), points, atol=1e-9)

    def test_tangencies(self):
        signs, delta = rounded_support(6)
        pts = signs * [8, 7, 4] + delta * 2
        for axis, lim in enumerate([8, 7, 4]):
            for side in (1, -1):
                on = pts[np.isclose(pts[:, axis], lim * side)]
                self.assertEqual(len(np.unique(on.round(8), axis=0)), 4)
        t = np.linspace(0, 2 * np.pi, 225)
        q = np.column_stack([np.cos(t), np.sin(t)]) * 60
        q[-1] = q[0]
        sm = uniform(fair(q), 128)
        np.testing.assert_allclose(np.linalg.norm(sm, axis=1), 60, atol=0.02)


if __name__ == "__main__":
    unittest.main()
