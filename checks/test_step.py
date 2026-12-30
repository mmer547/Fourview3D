"""Shared STEP export tests. Open CASCADE is optional for the round trip."""

import contextlib
import io
import json
import re
import tempfile
import unittest
import zipfile
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh

from fourview import Result, reconstruct
from fourview.__main__ import main
from fourview.step import export_step


class StepTests(unittest.TestCase):
    def setUp(self):
        self.mesh = trimesh.creation.box([6, 8, 10])
        self.mesh.apply_translation([17, -4, 5])
        self.stl = self.mesh.export(file_type="stl")

    def test_coplanar_faces_and_units(self):
        data, info = export_step(self.stl)
        self.assertTrue(data.startswith(b"ISO-10303-21;"))
        self.assertTrue(data.endswith(b"END-ISO-10303-21;\n"))
        self.assertIn(b"SI_UNIT(.MILLI.,.METRE.)", data)
        self.assertEqual(info["faces"], 6)
        self.assertEqual(data.count(b"POLY_LOOP("), 6)
        self.assertEqual(info["size_mm"], [6, 8, 10])
        self.assertAlmostEqual(info["volume_mm3"], 480)
        self.assertEqual(info["max_bound_shift_mm"], 0)
        definitions = re.findall(rb"#(\d+)=", data)
        self.assertEqual(len(definitions), len(set(definitions)))
        self.assertEqual(set(definitions), set(re.findall(rb"#(\d+)", data)))

    def test_hole_and_simplification(self):
        ring = trimesh.creation.annulus(r_min=4, r_max=6, height=8, sections=80)
        data, info = export_step(ring.export(file_type="stl"))
        self.assertEqual(data.count(b"FACE_BOUND("), 2)
        self.assertEqual(info["faces"], 162)
        sphere = trimesh.creation.icosphere(4, radius=10)
        _, reduced = export_step(sphere.export(file_type="stl"), 0.05)
        self.assertLess(reduced["triangles_after"], reduced["triangles_before"])
        self.assertLessEqual(abs(reduced["volume_change_pct"]), 1)
        self.assertLessEqual(reduced["max_bound_shift_mm"], 0.05)

    def test_files_and_report(self):
        for human in (False, True):
            files = {"figure.stl": self.stl, "figure.glb": b"glb"} if human else {}
            r = Result(self.mesh, {}, [], files)
            self.assertIsNone(r.step)
            self.assertNotIn("step", r.report)
            data = r.add_step()
            self.assertEqual(r.step, data)
            self.assertEqual(r.stl, self.stl)
            name = "figure.step" if human else "model.step"
            with zipfile.ZipFile(io.BytesIO(r.zip())) as archive:
                self.assertEqual(archive.read(name), data)
                record = json.loads(archive.read("report.json" if human else "decision.json"))
                self.assertEqual(record["step"]["file"], name)
                if human:
                    self.assertEqual(archive.read("figure.glb"), b"glb")
            with self.assertRaises(ValueError):
                r.add_step(-1)
            self.assertEqual(data, r.step)

    def test_reject_invalid(self):
        for value in (-1, np.nan, np.inf, "0", True):
            with self.assertRaises(ValueError):
                export_step(self.stl, value)
        with self.assertRaises(ValueError):
            reconstruct("lens", [], step="yes")
        with self.assertRaises(ValueError):
            reconstruct("lens", [], step_tolerance=0.1)
        self.mesh.update_faces(np.arange(11))
        for broken in (self.mesh.export(file_type="stl"), b"garbage"):
            with self.assertRaises(ValueError):
                export_step(broken)

    def test_cli_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "box.stl"
            src.write_bytes(self.stl)
            dest = Path(folder) / "box.stp"
            with patch("sys.argv", ["fourview", "step", str(src), "--out", str(dest)]):
                with contextlib.redirect_stdout(io.StringIO()):
                    main()
                self.assertIn(b"FACETED_BREP(", dest.read_bytes())
                dest.write_bytes(b"preserve")
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main()
                self.assertEqual(dest.read_bytes(), b"preserve")

    @unittest.skipUnless(find_spec("OCP"), "Open CASCADE not installed")
    def test_step_import(self):
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        from OCP.BRepCheck import BRepCheck_Analyzer
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_Reader
        from OCP.TopAbs import TopAbs_SOLID
        from OCP.TopExp import TopExp_Explorer

        ring = trimesh.creation.annulus(r_min=2, r_max=4, height=8, sections=48)
        ring.apply_translation([12, 3, -1])
        data, info = export_step(ring.export(file_type="stl"))
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder) / "part.step"
            dst.write_bytes(data)
            reader = STEPControl_Reader()
            self.assertEqual(reader.ReadFile(str(dst)), IFSelect_RetDone)
            self.assertEqual(reader.TransferRoots(), 1)
            part = reader.OneShape()
            self.assertTrue(BRepCheck_Analyzer(part).IsValid())
            solids = TopExp_Explorer(part, TopAbs_SOLID)
            self.assertTrue(solids.More())
            solids.Next()
            self.assertFalse(solids.More())
            props = GProp_GProps()
            BRepGProp.VolumeProperties_s(part, props)
            self.assertAlmostEqual(props.Mass(), info["volume_mm3"], places=4)
            bounds = Bnd_Box()
            BRepBndLib.AddOptimal_s(part, bounds, False, False)
            np.testing.assert_allclose(bounds.Get(), ring.bounds.ravel(), atol=1e-6)
