"""Synthetic checks only. No private photographs or fitted masks are needed."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from fourview import calibrated, markers, matte, metric, ribs
from fourview.geometry import camera
from fourview.mesh import verify
from fourview.models import board_car, faceted, panels
from fourview.native import rasterize


def view(azimuth, elevation):
    R = camera(azimuth, elevation) * np.array([[1], [1], [-1]])
    return markers.Camera((480, 640), {}, 800.0, R, np.array([0.0, 0.0, 170.0]), 0.7, True)


class CalibrationTests(unittest.TestCase):
    def test_consensus_preserves_projection_and_ignores_grazing_view(self):
        cameras = [view(az, el) for az, el in [(0, 30), (40, 64), (95, 80), (160, 35), (235, 2)]]
        delta = np.array([2.0, -1.0])
        offsets = [c.R[:2, :2] @ delta for c in cameras]
        offsets[-2] = [5.0, 3.0]
        offsets[-1] = [10.0, 0.0]
        d = calibrated.consensus(cameras, offsets)
        np.testing.assert_allclose(d, delta, atol=0.001)
        xyz = np.array([[1.0, -8.0, 3.0], [2.0, 12.0, 26.0]])
        for c, xy in zip(cameras, offsets, strict=True):
            before = calibrated.shifted(c, xy)
            after = calibrated.shifted(c, np.r_[xy, 0.0] - c.R[:, :2] @ d)
            np.testing.assert_allclose(before.project(xyz), after.project(xyz + np.r_[d, 0.0]))
            np.testing.assert_allclose(c.t, [0.0, 0.0, 170.0])

    def test_joint_fit_must_explain_every_tag(self):
        c = view(35, 55)
        tags = {j: c.project(np.c_[markers.corners(j), np.zeros(4)]) for j in (0, 2, 4, 6)}
        find = cv.findHomography

        def partial(xy, uv, method, *args):
            if method == cv.RANSAC:
                return find(xy[:-4], uv[:-4], 0)
            return find(xy, uv, method, *args)

        tags[6] = tags[6] + [3.1, 0]
        with patch.object(cv, "findHomography", partial):
            self.assertEqual(len(markers.homography(tags, c.shape)[0]), 4)
            tags[6] += 40
            self.assertNotIn(6, markers.homography(tags, c.shape)[0])

    def test_neutral_texture_and_alpha(self):
        c = view(0, 85)
        image = np.full(c.shape, 220, np.uint8)
        rng = np.random.default_rng(123)
        image[180:300, 210:430] = rng.integers(163, 205, (120, 220), dtype=np.uint8)
        image[210:255, 245:395] = 12
        rgb = np.repeat(image[..., None], 3, axis=2)
        info = {}
        mask = metric.foreground(rgb, None, c, color=True, diagnostics=info)
        self.assertEqual(info["method"], "board_texture")
        self.assertTrue(mask[195, 225])
        self.assertFalse(mask[305, 438])
        alpha = image < 50
        constrained = metric.foreground(rgb, alpha, c, color=True)
        self.assertFalse(constrained[195, 225])

    def test_shadow_ramp_only_on_upright_views(self):
        mask = np.zeros((160, 200), np.uint8)
        mask[30:133, 40:160] = 1
        g = np.full(mask.shape, 220, np.uint8)
        g[30:113, 40:160] = 8
        g[113:133, 40:160] = np.arange(20)[:, None] * 3 + 10
        trimmed = matte.contact_shadow(g, mask, view(0, 20))
        self.assertTrue(trimmed[105, 100])
        self.assertFalse(trimmed[130, 100])
        np.testing.assert_array_equal(matte.contact_shadow(g, mask, view(0, 85)), mask)


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.s = np.array([14, 24, 3, 15, 3, 5, -21, 21, 0.5, 5, 12, 17, -8, 11, 1.0], float)

    def test_angular_selection_on_an_untextured_vehicle(self):
        shape = np.array(
            [12.0, 22.0, 3.8, 14.0, 3.5, 5.0, -22.0, 21.0, 0.7, 5.0, 11.0, 15.0, -6.0, 9.0, 1.0]
        )
        mesh = faceted.solid(shape)
        _, R, _ = calibrated.placement([1, np.pi / 2, 0.0, 0.0])
        mesh.vertices = mesh.vertices @ R.T
        cameras = [view(*args) for args in [(0, 15), (90, 19), (0, 88), (205, 35)]]
        views = []
        for c in cameras:
            _, ids = rasterize(mesh, c.project(mesh.vertices), c.shape)
            views.append((np.zeros((*c.shape, 3), "uint8"), (ids >= 0).astype("uint8")))
        result = board_car.reconstruct(cameras, views)
        vehicle = result.report["vehicle"]
        self.assertEqual(vehicle["family"], "faceted")
        self.assertFalse(vehicle["opening_candidate"])
        self.assertNotIn("side_features", vehicle)
        np.testing.assert_allclose(result.mesh.extents, mesh.extents, atol=0.75)

    def test_support_and_stl_envelope(self):
        points, basis, _ = faceted.model(self.s)
        expected = np.vstack(faceted.components(self.s))
        np.testing.assert_allclose(points, expected, atol=1e-10)
        delta = np.linspace(-0.2, 0.2, len(self.s))
        np.testing.assert_allclose(
            points + basis @ delta, np.vstack(faceted.components(self.s + delta)), atol=1e-10
        )
        box = (9.0, 31.0, 9.0)
        window = np.array([[-17.0, 16.5], [-8.0, 22.0], [6.0, 19.0], [6.0, 17.0]])
        body = faceted.solid(self.s)
        plain = faceted.solid(self.s, box, 5.0)
        raised = faceted.solid(self.s, box, 5.0, pitch=1.25)
        engraved = faceted.solid(
            self.s, box, 5.0, pitch=1.25, details=([-12.0, 0.0, 10.0], [window])
        )
        for m in [body, plain, raised, engraved]:
            verify(m)
            np.testing.assert_allclose(m.extents, [70, 29, 24], atol=1e-5)
        self.assertLess(raised.volume, body.volume)
        self.assertLess(plain.volume, raised.volume)
        self.assertLess(engraved.volume, raised.volume)

    def test_repeated_ribs_and_seam_disparity(self):
        y, x = np.mgrid[:100, :280]
        tile = np.zeros_like(x, dtype="f")
        self.assertIsNone(ribs.strip(tile))
        tile[(x >= 80) & (x < 235) & (y % 10 < 3)] = 32
        a, b, pitch = ribs.strip(tile)
        self.assertEqual(pitch, 10.0)
        self.assertIsNone(ribs.seam(tile, a + 12, b - 12, pitch))
        tile[:, 150:155] *= 2
        self.assertAlmostEqual(ribs.seam(tile, a + 12, b - 12, pitch), 152, delta=2)
        self.assertAlmostEqual(ribs.depth_at_seam(15.0, 20.0, [15, 0, 120], [100, 0, 100], 20), 5.0)
        self.assertIsNone(ribs.depth_at_seam(15.0, 15.0, [15, 0, 120], [16, 0, 100], 20))

    def test_single_dark_patch_is_not_a_wheel_pair(self):
        x = np.arange(-35, 35, 0.125)
        z = np.arange(24, 0, -0.125)
        image = np.full((len(z), len(x)), 165, np.uint8)
        for i, axle in enumerate([-22, 22]):
            image[np.hypot(x[None, :] - axle, z[:, None] - 5) < 6] = 10
            evidence = panels.wheel_pair(image, x, z, self.s, 55)
            if not i:
                self.assertIsNone(evidence)
            else:
                np.testing.assert_allclose(evidence, [5, -22, 22], atol=0.6)
