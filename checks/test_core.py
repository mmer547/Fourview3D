"""Run as python -m unittest checks.test_core. Uses only the supplied synthetic photos."""

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np
import trimesh

from fourview import reconstruct
from fourview.capture import RIGID, STANDING, decode, folder_source
from fourview.geometry import active, projection_jacobian, rotation
from fourview.mesh import verify

EXAMPLES = Path(__file__).resolve().parents[1] / "fourview" / "examples"


class CommonTests(unittest.TestCase):
    def test_pinhole_and_gradient(self):
        rng = np.random.default_rng(12)
        points = rng.normal(size=(11, 3))
        basis = rng.normal(size=(11, 3, 3))
        x = np.array([0.13, 0.09, -0.12, 0.5, 0.04, -0.05, 0.17, 2.4, -2.0, 3.0])
        for pre in (True, False):

            def evaluate(p):
                return projection_jacobian(
                    points + basis @ p[:3],
                    basis,
                    np.eye(3),
                    p[4:],
                    np.array([171.0, 128.0]),
                    p[3],
                    343,
                    scale_first=pre,
                )

            jac = evaluate(x)[1]
            num = np.stack(
                [(evaluate(x + d)[0] - evaluate(x - d)[0]) / 2e-6 for d in np.eye(len(x)) * 1e-6],
                axis=-1,
            )
            np.testing.assert_allclose(jac, num, rtol=1e-5, atol=1e-6)
        a = rotation(np.eye(3), x[4:7])
        b = rotation(np.eye(3), x[4:7], phase_shift=False)
        np.testing.assert_allclose(a[1], b[1], rtol=0, atol=1e-15)

    def test_native_dense_agreement(self):
        xy = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
        obs = np.array([[-0.4, 0.75], [1.0, 2.5], [0.2, 0.7]])
        dense, edges = active(xy, [(0, 4)], obs)
        streamed, ids = active(np.tile(xy, (1000, 1)), [np.arange(4)], obs)
        np.testing.assert_array_equal(edges, ids)
        np.testing.assert_allclose(dense, streamed, atol=1e-12)
        np.testing.assert_allclose(dense[:, 0], [0.4, 0.5, -0.2])

    def test_background(self):
        a = np.zeros((320, 270, 4), np.uint8)
        a[40:280, 80:190, 3] = 255
        a[10:14, 25:29, 3] = 255
        for policy in [RIGID, STANDING]:
            mask = decode(cv.imencode(".png", a)[1].tobytes(), policy=policy)[1]
            self.assertEqual(mask.sum(), 240 * 110)
            with self.assertRaises(ValueError):
                decode(cv.imencode(".png", a[55:])[1].tobytes(), policy=policy)

    def test_bad_inputs(self):
        for k, params in [
            ("lens", {"length": float("nan")}),
            ("objects", {"mode": "vessel"}),
            ("lens", {"stature": 1600}),
            ("objects", {"limit": 7}),
            ("figure", {"views": 2}),
            ("figure", {"legacy_order": True, "views": 4}),
            ("unknown", {}),
        ]:
            with self.subTest(k=k, params=params), self.assertRaises(ValueError):
                reconstruct(k, lambda i: None, **params)
        with tempfile.TemporaryDirectory() as dest:
            for ext in ["png", "JPG"]:
                (Path(dest) / ("0." + ext)).touch()
            with self.assertRaises(ValueError):
                folder_source(dest)(0)

    def test_pipeline(self):
        for k, settings, expected in [
            ("lens", dict(length=75), 75),
            ("objects", dict(length=80), 80),
            ("figure", dict(views=3, height=120), 120),
        ]:
            with self.subTest(target=k):
                calls = []
                source = folder_source(EXAMPLES / k)

                def photo(i):
                    calls.append(i)
                    return source(i)

                result = reconstruct(k, photo, **settings)
                self.assertEqual(calls, list(range(result.used)))
                self.assertEqual(result.used, 3 if k == "figure" else 4)
                self.assertEqual(len(result.report["segmentation"]), result.used)
                for i, value in enumerate(result.report["mask_iou_pct"]):
                    self.assertGreater(value, 80)
                    self.assertIn(f"mask/{i}.png", result.files)
                    self.assertIn(f"check/{i}.jpg", result.files)
                self.assertEqual(len(result.report["mask_iou_pct"]), result.used)
                mesh = trimesh.load(io.BytesIO(result.stl), file_type="stl")
                verify(mesh)
                self.assertAlmostEqual(max(mesh.extents), expected, places=3)
                with zipfile.ZipFile(io.BytesIO(result.zip())) as z:
                    self.assertIsNone(z.testzip())
                    self.assertEqual(set(z.namelist()), set(result.files))
                with tempfile.TemporaryDirectory() as d:
                    result.save(d)
                    with self.assertRaises(ValueError):
                        result.save(d)
                if k == "figure":
                    scene = trimesh.load(
                        io.BytesIO(result.files["figure.glb"]), file_type="glb", process=False
                    )
                    self.assertAlmostEqual(scene.extents[1] * 1000, expected, places=3)
                    self.assertGreater(result.report["export"]["support_margin_mm"], 0)
                else:
                    self.assertEqual(result.status, "ready")

    def test_more(self):
        for k, mm in [("lens", 75), ("objects", 80)]:
            photos = [(EXAMPLES / k / f"{i}.png").read_bytes() for i in range(3)]
            r = reconstruct(k, photos, length=mm)
            self.assertEqual((r.status, r.used, r.report["next_index"]), ("more", 3, 3))


if __name__ == "__main__":
    unittest.main()
