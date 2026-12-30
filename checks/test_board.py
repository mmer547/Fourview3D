"""Marker tests use an in-memory projection. No photos, PDF tools or network required."""

import unittest

import cv2 as cv
import numpy as np
from fourview.geometry import camera, rot
from tools import board


class BoardTests(unittest.TestCase):
    def test_pose(self):
        image = np.full((2100, 2970), 255, np.uint8)
        for i, (x, y) in enumerate(board.locations):
            u, v = 1485 + x * 10, 1050 - y * 10
            image[v - 120 : v + 120, u - 120 : u + 120] = cv.aruco.generateImageMarker(board.D, i, 240)
        for angles in [(-40, 35, 5), (53, 48, -6), (-139, 30, 0), (132, 55, 3)]:
            with self.subTest(angles=angles):
                yaw, pitch, roll = angles
                axes = rot(np.radians(roll)) @ camera(yaw, pitch)[:2]
                R = np.vstack([axes, np.cross(*axes)])
                t = np.column_stack((R[:, :2], [0, 0, 380]))
                K = np.array([[1450, 0, 640], [0, 1450, 480], [0, 0, 1.0]])
                H = K @ t @ np.array([[0.1, 0, -148.5], [0, -0.1, 105], [0, 0, 1]])
                frame = cv.warpPerspective(image, H, (1280, 960), borderValue=180)
                result = board.detect(frame)
                self.assertEqual(sorted(result["markers"]), list(range(8)))
                np.testing.assert_allclose(result["angles_deg"], angles, atol=2)

    def test_empty(self):
        with self.assertRaisesRegex(ValueError, "four or more"):
            board.detect(np.full((200, 200), 255, np.uint8))
