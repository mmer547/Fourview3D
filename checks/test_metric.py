"""End-to-end tests on an independent known solid, never on private photos."""

import io
import json
import unittest

import cv2 as cv
import numpy as np
import trimesh

from fourview import reconstruct
from fourview.board_example import render
from fourview.markers import calibrate, detect_corners
from fourview.mesh import verify


class MetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pictures = [render(i) for i in range(5)]

    def test_size_and_pose(self):
        r = reconstruct("board", self.pictures)
        model = trimesh.load(io.BytesIO(r.stl), file_type="stl")
        verify(model)
        np.testing.assert_allclose(model.extents, [48, 34, 42], atol=0.8)
        self.assertLess(abs(model.bounds[0, 2]), 0.01)
        report = json.loads(r.files["decision.json"])
        self.assertGreater(min(report["mask_iou_pct"]), 96)
        self.assertEqual(report["edges"]["shape"], "step")
        self.assertAlmostEqual(report["edges"]["level_mm"], 12, delta=0.4)
        # Lower slab and upright, both measured in cubic millimetres.
        self.assertAlmostEqual(model.volume, (48 * 12 + 24 * 30) * 34, delta=1500)
        self.assertEqual(report["used"], 5)
        for i, (pose, frame) in enumerate(zip(report["pose"], report["board"]["frames"], strict=True)):
            self.assertLess(frame["rms_px"], 1.5)
            self.assertAlmostEqual(pose["focal_px"], 1000, delta=30)
            self.assertIn(f"check/{i}.jpg", r.files)
            self.assertIn(f"mask/{i}.png", r.files)

    def test_sparse_and_repositioned_bottom(self):
        photos = [
            render(0, ids=[5]),
            self.pictures[1],
            render(2, ids=[1]),
            self.pictures[3],
            render(4, flipped=True),
        ]
        r = reconstruct("board", photos, flip_last=True)
        board = r.report["board"]
        self.assertTrue(board["flip_last"])
        self.assertEqual(board["frames"][0]["ids"], [5])
        self.assertFalse(board["frames"][2]["anchor"])
        self.assertGreater(min(r.report["mask_iou_pct"]), 90)
        np.testing.assert_allclose(r.mesh.extents, [48, 34, 42], atol=1.25)

    def test_ambiguous_input(self):
        with self.assertRaisesRegex(ValueError, "3方向"):
            reconstruct("board", self.pictures[:1] * 3)
        with self.assertRaisesRegex(ValueError, "底面"):
            reconstruct("board", self.pictures[:3], flip_last=True)
        with self.assertRaisesRegex(ValueError, "連番"):
            reconstruct("board", [self.pictures[0], None, self.pictures[2]])
        with self.assertRaisesRegex(ValueError, "マーカー"):
            reconstruct(
                "board",
                self.pictures[:2]
                + [cv.imencode(".png", np.full((300, 300), 255, np.uint8))[1].tobytes()],
            )
        image = cv.imdecode(np.frombuffer(render(0, ids=[5]), np.uint8), 0)
        with self.assertRaisesRegex(ValueError, "4個以上"):
            calibrate([detect_corners(image)], [image.shape])


if __name__ == "__main__":
    unittest.main()
