"""Optional CAD export, including actual STEP re-imports by Open CASCADE."""

import io
import json
import unittest
import zipfile
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
import trimesh

from fourview import Result
from fourview.step import export_step


class CadOptions(unittest.TestCase):
    def test_patch_samples(self):
        from fourview.freeform import grid

        vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0.2], [0, 1, 0]])
        mid = np.array([[0, 0, 0.03], [0.01, 0, 0], [0, 0.02, 0], [0, 0, -0.04]])
        delta = np.array([0, 0, 0.05])
        p = grid(vertices, mid, delta)
        b = np.array([0.25, 0.5, 0.25])
        np.testing.assert_allclose(np.einsum("i,j,ijk->k", b, b, p), vertices.mean(0) + delta)
        samples = [b @ p[:, 0], b @ p[2, :], b @ p[:, 2], b @ p[0, :]]
        np.testing.assert_allclose(samples, 0.5 * (vertices + np.roll(vertices, -1, axis=0)) + mid)

    def test_reject_options(self):
        for cad, tol in [("light", 0), (True, 0.05), (1, 0)]:
            with self.assertRaises(ValueError):
                export_step(b"", tol, cad=cad)

    def test_missing_dependency(self):
        with patch.dict("sys.modules", {"igl": None}):
            with self.assertRaisesRegex(ValueError, "requirements-cad.txt"):
                export_step(b"", cad=True)
            data, _ = export_step(trimesh.creation.box().export(file_type="stl"))
            self.assertIn(b"FACETED_BREP(", data)


@unittest.skipUnless(find_spec("OCP") and find_spec("igl"), "optional CAD dependencies missing")
class CadTests(unittest.TestCase):
    def test_box_result(self):
        result = Result(trimesh.creation.box([6, 8, 10]), {}, [])
        stl = result.stl
        data = result.add_step(cad=True)
        self.assertEqual(result.stl, stl)
        self.assertEqual(data.count(b"ADVANCED_FACE("), 6)
        with zipfile.ZipFile(io.BytesIO(result.zip())) as archive:
            self.assertEqual(archive.read("model.step"), data)
            info = json.loads(archive.read("decision.json"))["step"]
            self.assertTrue(info["checked"])
            self.assertEqual(info["surfaces"]["Plane"], 6)

    def test_tilted_annulus(self):
        solid = trimesh.creation.annulus(4, 6, 8, sections=48)
        solid.apply_transform(trimesh.transformations.rotation_matrix(0.4, [0.35, -0.42, 1]))
        data, info = export_step(solid.export(file_type="stl"), cad="standard")
        self.assertIn(b"CYLINDRICAL_SURFACE(", data)
        self.assertEqual(info["surfaces"]["Plane"], 2)
        self.assertGreaterEqual(info["surfaces"]["Cylinder"], 2)
        self.assertLess(info["faces"], 20)
        self.assertAlmostEqual(info["volume_mm3"], np.pi * (36 - 16) * 8, delta=0.01)

    def test_smooth(self):
        solid = trimesh.creation.icosphere(3, radius=10)
        data, info = export_step(solid.export(file_type="stl"), cad="fine")
        self.assertIn(b"B_SPLINE_SURFACE_WITH_KNOTS(", data)
        self.assertEqual(info["quality"], "fine")
        self.assertGreater(info["surfaces"]["BSplineSurface"], 100)
        self.assertLess(info["faces"], len(solid.faces))
        self.assertLess(abs(info["volume_change_pct"]), 1)

    def test_fallback(self):
        stl = trimesh.creation.box().export(file_type="stl")
        with patch("fourview.cad.inspect_solid", side_effect=ValueError("invalid")):
            data, info = export_step(stl, cad=True)
        self.assertEqual(info["method"], "fallback")
        self.assertFalse(info["checked"])
        self.assertEqual(data.split(b"DATA;")[1], export_step(stl)[0].split(b"DATA;")[1])
