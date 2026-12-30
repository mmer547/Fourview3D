"""Stable rest geometry, coupled edits and rejection tests for the CAD backend."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh

from fourview import Result
from fourview.__main__ import main
from fourview.native import has_crossing
from fourview.param_spline import deformation, dimensions, spline_model
from fourview.parametric import MODEL, create_model, rebuild_model


class LocalControlTests(unittest.TestCase):
    def test_pairs_and_falloff(self):
        centers = [[8, 3, 4], [-8, 3, 4], [-8, -4, 4], [8, -4, 4]]
        geom = dict(
            records=[
                dict(
                    id=f"CYLINDER_CANDIDATE_{i + 1:03}",
                    center_mm=p,
                    axis=[0, 1, 0],
                    span_mm=2,
                    radius_mm=3,
                )
                for i, p in enumerate(centers)
            ]
        )
        d = dimensions(geom)
        self.assertEqual(
            [k for k in d if k.endswith(".pitch")], ["AXES_001_002.pitch", "AXES_003_004.pitch"]
        )
        self.assertAlmostEqual(d["AXES_001_002.pitch"], 16)
        xyz = np.array([[11.0, 3, 4], [8, -4, 4], [80, 3, 4]])
        out = deformation(
            xyz, [(np.array(centers[0]), np.array([0, 1, 0]), 3, 2, 0.1, [0.1, 0, 0])]
        )
        np.testing.assert_allclose(out[0], [11.4, 3, 4])
        np.testing.assert_array_equal(out[1:], xyz[1:])

    def test_pitch_and_diameter_share_the_rest_frame(self):
        records = [
            dict(
                id=f"CYLINDER_CANDIDATE_{i:03}",
                center_mm=[x, 0, 0],
                axis=[0, 1, 0],
                span_mm=2,
                radius_mm=2,
            )
            for i, x in enumerate((-10, 10), 1)
        ]
        geometry = dict(
            vertices=[[-12, 0, 0], [-8, 0, 0], [8, 0, 0], [12, 0, 0]],
            records=records,
            mid=[],
            center=[],
            triangles=[],
            quads=[],
            edges=[],
            ids=[],
            retries=[],
            groups=[],
            tri_tags=[],
            quad_tags=[],
        )
        base = {"model.scale": 1.0, **dimensions(geometry)}
        changes = {**base, "AXES_001_002.pitch": 22.0, "CYLINDER_CANDIDATE_001.diameter": 3.6}
        with patch("fourview.param_spline.encode_smooth") as writer:
            spline_model(geometry, changes, base)
        exported = writer.call_args.kwargs
        np.testing.assert_allclose(exported["vertices"][:, 0], [-12.8, -9.2, 9.0, 13.0])
        self.assertEqual(exported["records"][0]["radius_mm"], 1.8)
        self.assertEqual(records[0]["radius_mm"], 2)
        self.assertEqual(exported["records"][1]["center_mm"], [11.0, 0.0, 0.0])

    def test_triangle_crossing(self):
        a = trimesh.Trimesh(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -1], [0.2, 0.2, 1], [1, 1, 0]],
            [[0, 1, 2], [3, 4, 5]],
            process=False,
        )
        self.assertTrue(has_crossing(a))
        a.vertices[3:] += np.array([3.0, 0, 0])
        self.assertFalse(has_crossing(a))
        self.assertFalse(has_crossing(trimesh.creation.box()))


def fit(m):
    return create_model(m.export(file_type="stl"))


@unittest.skipUnless(find_spec("OCP") and find_spec("igl"), "optional CAD dependencies missing")
class EditTests(unittest.TestCase):
    def test_round_blind(self):
        block = trimesh.creation.box([36, 20, 10])
        drill = trimesh.creation.cylinder(radius=3, height=10, sections=48)
        drill.apply_translation([4, 0, 5])
        model = fit(trimesh.boolean.difference([block, drill]))
        initial = model.files[MODEL]
        dims = {"BLIND_HOLE_001.depth": 4.5, "BLIND_HOLE_001.diameter": 7.2}
        result = rebuild_model(initial, dims)
        self.assertAlmostEqual(result.report["volume_mm3"], 7200 - 4.5 * np.pi * 3.6**2, places=3)
        self.assertEqual(initial, model.files[MODEL])
        back = rebuild_model(result.files[MODEL], model.model["defaults"])
        self.assertEqual(back.step.split(b"DATA;")[1], model.step.split(b"DATA;")[1])
        with self.assertRaises(ValueError):
            rebuild_model(initial, {"BLIND_HOLE_001.depth": 14})
        boss = fit(trimesh.boolean.union([block, drill]))
        bigger = rebuild_model(boss.model, {"CYLINDER_001.diameter": 8})
        self.assertAlmostEqual(bigger.report["volume_mm3"], 7200 + 5 * np.pi * 16, places=3)

    def test_tilted_round(self):
        m = trimesh.creation.annulus(4, 6, 8, sections=48)
        m.apply_transform(trimesh.transformations.rotation_matrix(0.4, [0.35, -0.42, 1]))
        r = fit(m)
        key = next(k for k in r.model["values"] if k.startswith("THROUGH_HOLE"))
        rebuilt = rebuild_model(r.model, {key: 9})
        self.assertAlmostEqual(rebuilt.report["volume_mm3"], 8 * np.pi * (36 - 4.5**2), places=3)
        with self.assertRaises(ValueError):
            rebuild_model(r.model, {key: 13})

    def test_rectangular_and_scale(self):
        body = trimesh.creation.box([25, 20, 8])
        hole = trimesh.creation.box([7, 9, 16])
        m = trimesh.boolean.difference([body, hole])
        m.apply_transform(trimesh.transformations.rotation_matrix(0.18, [0.3, 0.1, 0.2]))
        r = Result(m, {}, [])
        data = r.add_step(cad=True)
        values = json.loads(r.files[MODEL])["values"]
        self.assertAlmostEqual(values["THROUGH_HOLE_001.width"], 7, places=5)
        self.assertEqual(
            rebuild_model(r.files[MODEL]).step.split(b"DATA;")[1], data.split(b"DATA;")[1]
        )
        rebuilt = rebuild_model(r.files[MODEL], {"THROUGH_HOLE_001.height": 8, "model.scale": 1.1})
        self.assertAlmostEqual(rebuilt.report["volume_mm3"], (500 - 7 * 8) * 8 * 1.1**3, places=2)
        r.add_step()
        self.assertFalse({MODEL, "parameters.csv"} & r.files.keys())

    def test_tangent_radius(self):
        theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        xy = 2 * np.stack([np.cos(theta), np.sin(theta)], axis=1)
        corners = np.array([[i, j] for i in (-6, 6) for j in (-3, 3)])
        pairs = (xy[None] + corners[:, None]).reshape(-1, 2)
        mesh = trimesh.convex.convex_hull(
            np.vstack([np.column_stack([pairs, np.full(len(pairs), z)]) for z in (-2, 2)])
        )
        r = fit(mesh)
        changed = rebuild_model(r.model, {"FILLET_001.radius": 2.5})
        self.assertEqual(changed.report["faces"], r.report["faces"])
        self.assertAlmostEqual(
            changed.report["volume_mm3"] - r.report["volume_mm3"],
            -4 * (1 - np.pi / 4) * (2.5**2 - 4),
            places=3,
        )

    def test_spline(self):
        project = fit(trimesh.creation.icosphere(3, radius=10))
        self.assertEqual(project.model["method"], "spline")
        result = rebuild_model(project.files[MODEL], {"model.scale": 1.05})
        np.testing.assert_allclose(
            result.report["size_mm"], np.array(project.report["size_mm"]) * 1.05, atol=1e-5
        )

    def test_invalid(self):
        r = fit(trimesh.creation.box())
        for value in [np.nan, 0, -1, True, "1", 11]:
            with self.assertRaises(ValueError):
                rebuild_model(r.model, {"model.scale": value})
        for change in [{"bad": 1}, []]:
            with self.assertRaises(ValueError):
                rebuild_model(r.model, change)
        with self.assertRaises(ValueError):
            rebuild_model(b"{}")
        with tempfile.TemporaryDirectory() as folder:
            r.save(folder)
            with self.assertRaises(ValueError):
                r.save(folder)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as folder, patch("builtins.print"):
            d = Path(folder)
            (d / "box.stl").write_bytes(trimesh.creation.box().export(file_type="stl"))
            with patch(
                "sys.argv",
                ["fourview", "parametric", str(d / "box.stl"), "--out", str(d / "first")],
            ):
                main()
            with patch(
                "sys.argv",
                [
                    "fourview",
                    "rebuild",
                    str(d / "first" / MODEL),
                    "--set",
                    "model.scale=1.2",
                    "--out",
                    str(d / "next"),
                ],
            ):
                main()
            info = json.loads((d / "next" / "cad-report.json").read_bytes())
            np.testing.assert_allclose(info["size_mm"], [1.2] * 3)
