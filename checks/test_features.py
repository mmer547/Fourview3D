"""Independent synthetic checks for interior lines and completion."""

import unittest

import cv2 as cv
import numpy as np
import trimesh

from fourview import completion, feature_lines, recess, reconstruct
from fourview.refine import Camera


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(np.eye(3), 6.0, np.zeros(2), 600.0)

    def test_reflection_and_ambiguity(self):
        # Only the two sides of this asymmetric wedge match.
        points = [
            [x, y, z] for y in (-5, 5) for x, z in [(0, 0), (22, 0), (18, 9), (4, 14), (-2, 8)]
        ]
        mesh = trimesh.convex.convex_hull(np.array(points, dtype=float))
        axis, scores = completion.reflection(mesh)
        self.assertEqual(axis, 1, scores)
        self.assertIsNone(completion.reflection(trimesh.creation.box([10, 20, 30]))[0])
        points[2][1] = -11
        self.assertIsNone(
            completion.reflection(trimesh.convex.convex_hull(np.array(points, dtype=float)))[0]
        )

    def test_mirror_displacement_and_locked_bounds(self):
        mesh = trimesh.creation.box([30, 20, 10])
        mesh.apply_translation([1, 3, 5])
        grid = completion.Local(mesh, 1)
        rng = np.random.default_rng(401)
        state = rng.standard_normal(grid.size)
        xyz = np.array([[0, 0, 4], [0, 6, 4], [2, 3, 10], [16, 2, 3]])
        delta = grid.displacement(xyz, state)
        self.assertGreater(np.linalg.norm(delta[0]), 0.01)
        np.testing.assert_allclose(delta[0], delta[1] * [1, -1, 1], atol=1e-12)
        self.assertEqual(delta[2, 2], 0.0)
        self.assertEqual(delta[3, 0], 0.0)
        d = rng.normal(size=xyz.shape)
        np.testing.assert_allclose(grid.jac(xyz, d) @ state, (delta * d).sum(1), atol=1e-12)

    def test_only_opposed_rims_move(self):
        poly = np.array([[20, 22], [80, 22], [80, 78], [20, 78]])
        gray = np.full((101, 101), 44, "uint8")
        np.testing.assert_array_equal(poly, feature_lines.paired_rim(poly, gray))
        gray[21:80, :] = 5
        new = feature_lines.paired_rim(poly, gray)
        np.testing.assert_array_equal(new[:, 0], poly[:, 0])
        np.testing.assert_allclose(new.mean(0), poly.mean(0))
        self.assertAlmostEqual(new[0, 1], 20.5, delta=0.4)
        gray[80:, :] = 5
        np.testing.assert_array_equal(poly, feature_lines.paired_rim(poly, gray))

    def test_two_wall_depth(self):
        # Known camera distance of 100 mm. A flat floor 8 mm below the rim
        # occupies 100/108 of the width in projection.
        y, x = np.abs(np.mgrid[-120:121, -120:121]) / 6
        half = np.array([14, 11])
        norm = np.maximum(x / 14, y / 11)
        gray = np.where(norm > 1, 210, np.where(norm > 100 / 108, 32, 125)).astype("uint8")

        def measure(image):
            rgb = cv.cvtColor(cv.GaussianBlur(image, (0, 0), 0.8), cv.COLOR_GRAY2RGB)
            return recess.depth_from_edges(self.camera, rgb, np.zeros(3), half, np.eye(3), 16)

        depth = measure(gray)
        self.assertIsNotNone(depth)
        self.assertAlmostEqual(depth["depth_mm"], 8, delta=1.0)
        self.assertIsNone(measure(np.where(norm > 1, 210, 35).astype("uint8")))
        self.assertIsNone(measure(np.full_like(gray, 125)))
        gray[gray == 32] = np.where(x[gray == 32] > 13, 32, 125)
        gray[:, :121] = 125
        self.assertIsNone(measure(gray))

    def test_visible_lines_and_mask_guard(self):
        # The silhouette of a box alone offers no internal evidence. Add an
        # inset to the front and draw its four edges a few pixels farther out.
        body = trimesh.creation.box([30, 24, 8])
        body.apply_translation([0, 0, -4])
        mesh = recess.cut(body, np.zeros(3), np.array([9, 7]), np.eye(3), 3)
        mask = np.zeros((241, 241), "uint8")
        mask[48:193, 30:211] = 1
        rgb = np.repeat((mask * 187)[:, :, None], 3, axis=2)
        self.assertIsNone(feature_lines.observe(mesh, self.camera, (rgb, mask), 0))
        rgb[76:165, 64:177] = 40
        self.assertIsNone(feature_lines.observe(body, self.camera, (rgb, mask), 0))
        lines = feature_lines.observe(mesh, self.camera, (rgb, mask), 0)
        self.assertGreater(len(lines.weights), 50)
        # The distance prior attenuates subpixel corrections. Require an
        # outward step on each side, bringing the 2.5 px gap below 1 px.
        outward = np.sum((lines.source - 120) * lines.normal, axis=1)
        step = np.sign(outward) * lines.residual
        self.assertLess(np.median(abs(step - 2.5)), 1.0)
        self.assertGreater(
            completion.hidden_support(mesh, [self.camera], [(rgb, mask)], [lines], 2), 0
        )
        self.assertEqual(
            completion.hidden_support(mesh, [self.camera], [(rgb, mask)], [lines], None), 0
        )
        image = feature_lines.overlay(lines, mesh, self.camera, (rgb, mask))
        self.assertTrue(image.startswith(bytes.fromhex("ffd8")))

    def test_unsupported_options(self):
        for kind, opts in [
            ("lens", dict(fixed=True)),
            ("objects", dict(mode="vessel")),
            ("figure", {}),
        ]:
            with self.assertRaises(ValueError):
                reconstruct(kind, [b""] * 3, features=True, **opts)
        with self.assertRaises(ValueError):
            reconstruct("board", [b""] * 3, features="off")
