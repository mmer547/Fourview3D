"""Mixed surfaces using independently generated geometry and the printed board."""

import unittest

import cv2 as cv
import numpy as np
import trimesh

from fourview import mixed, reconstruct
from fourview.geometry import camera
from fourview.markers import DICTIONARY, LOCATIONS, corners
from fourview.mesh import verify


def sample_case(radius=7.0):
    a = np.linspace(0, 2 * np.pi, 192, endpoint=False) + np.pi / 192
    unit = np.column_stack([np.cos(a), np.sin(a)])
    ring = unit * radius + np.sign(unit) * ([26, 17] - np.array(radius))
    return np.vstack([np.column_stack([ring, np.full(len(ring), z)]) for z in [0, 29]])


def photograph(points, yaw, tilt):
    R = camera(yaw, tilt)

    def uv(xyz):
        q = xyz @ R.T
        return [479.5, 359.5] + 1100 * q[:, :2] / (318 - q[:, 2:])

    image = np.full((720, 960), 237, "uint8")
    src = np.array([[0, 0], [180, 0], [180, 180], [0, 180]], "f") - 0.5
    for i in range(len(LOCATIONS)):
        dst = uv(np.column_stack((corners(i), np.zeros(4))))
        H = cv.getPerspectiveTransform(src, dst.astype("f"))
        marker = cv.aruco.generateImageMarker(DICTIONARY, i, 180)
        layer = cv.warpPerspective(marker, H, image.shape[::-1], borderValue=255)
        np.minimum(image, layer, out=image)
    cv.fillConvexPoly(image, cv.convexHull(np.rint(uv(points)).astype("int32")), 32)
    return cv.imencode(".png", cv.GaussianBlur(image, (3, 3), 0.6))[1].tobytes()


def photos(radius):
    return [photograph(sample_case(radius), *p) for p in ((8, 23), (96, 31), (214, 56))]


class MixedTests(unittest.TestCase):
    def test_metric_case(self):
        # Same calibrated photos, no supplied dimensions, sharp horizontal
        # seams and round vertical corners. The truth is built independently.
        inputs = photos(7)
        before = reconstruct("board", inputs, mixed=False)
        r = reconstruct("board", inputs)
        self.assertEqual(r.used, 3)
        self.assertNotIn("mixed", before.report)
        self.assertEqual(r.report["mixed"]["method"], "rounded_body")
        self.assertAlmostEqual(r.report["mixed"]["disk_mm"], 7, delta=0.6)
        np.testing.assert_allclose(r.mesh.extents, [52, 34, 29], atol=0.65)
        self.assertAlmostEqual(r.mesh.bounds[0, 2], 0.0, delta=0.01)
        volume = (52 * 34 - (4 - np.pi) * 7**2) * 29
        self.assertLess(abs(r.mesh.volume - volume), abs(before.mesh.volume - volume))
        verify(r.mesh)

    def test_analytic_derivative(self):
        mesh = trimesh.creation.box((11, 23, 36))
        rng = np.random.default_rng(42)
        points = np.vstack([mesh.vertices, rng.uniform(*mesh.bounds, size=(120, 3))])
        normal = rng.normal(size=points.shape)
        for symmetry in (None, 1):
            grid = mixed.Lattice(mesh, symmetry)
            w = rng.normal(size=grid.size)
            d = grid.displacement(points, w)
            np.testing.assert_allclose(
                (normal * d).sum(1), grid.jac(points, normal) @ w, atol=1.0e-9
            )
            if symmetry is not None:
                p, s = grid.reflect(points)
                np.testing.assert_allclose(grid.displacement(p, w), d * s, atol=1.0e-9)

    def test_patch_classification(self):
        self.assertEqual(len(mixed.planar_regions(trimesh.creation.box())), 6)
        self.assertFalse(mixed.planar_regions(trimesh.creation.icosphere(subdivisions=3)))
        cylinder = trimesh.creation.cylinder(radius=3, height=12, sections=256)
        self.assertEqual(len(mixed.planar_regions(cylinder)), 2)

    def test_section_transition(self):
        from fourview.sections import corner_radii, fillet_solid

        class Rectified:
            def sample(self, u, v, z, *, mask):
                # Analytic 19 x 8 cross section. Tangency at x=8.3 and z=2.8.
                a, b = np.maximum(abs(u) - 8.3, 0), np.maximum(abs(z) - 2.8, 0)
                return np.uint8(np.hypot(a, b) <= 1.2) * 255

        radii = corner_radii(Rectified(), 0, 0, 19, 8)
        self.assertEqual(len(radii), 4)
        np.testing.assert_allclose(radii, 1.2, atol=0.14)
        body = fillet_solid(19, 8, 21, 1.2)
        self.assertAlmostEqual(body.volume(), 21 * (19 * 8 - (4 - np.pi) * 1.2**2), delta=1)

    def test_sealed_and_unobserved(self):
        from fourview import Result

        m = trimesh.creation.box((4, 3, 1))
        for report in (
            {"edges": {"applied": True}},
            {"mask_iou_pct": [34, 98, 99]},
            {"shape": "plate"},
        ):
            r = Result(m, report, [])
            initial = r.stl
            mixed.fit(r)
            self.assertFalse(report["mixed"]["applied"])
            self.assertEqual(r.stl, initial)

    def test_invalid(self):
        for kind, params in [
            ("lens", dict(mixed=1)),
            ("objects", dict(mode="vessel", mixed=True)),
            ("lens", dict(mixed=True, fixed=True)),
            ("figure", dict(mixed=True)),
        ]:
            with self.assertRaises(ValueError):
                reconstruct(kind, [b""] * 3, **params)


if __name__ == "__main__":
    unittest.main()
