"""Regression tests for shared CAD features, patch joining and provenance."""

import csv
import io
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
import trimesh

from fourview import Result
from fourview.cad_features import approximate_cylinders, fit_circle
from fourview.cad_patches import basis, strips
from fourview.freeform import grid
from fourview.step import export_step


class PatchTests(unittest.TestCase):
    def test_joint_fit_matches_surface(self):
        rng = np.random.default_rng(75)
        v, offsets, center = rng.normal(size=(4, 3)), rng.normal(size=(4, 3)), rng.normal(size=3)
        net = grid(v, offsets, center)
        t = np.array([0.08, 0.28, 0.5, 0.72, 0.92])
        b = np.column_stack([(1 - t) ** 2, 2 * t * (1 - t), t * t])
        control = np.vstack([v, offsets, center])
        samples = np.einsum("pi,qj,ijc->qpc", b, b, net)
        np.testing.assert_allclose(basis() @ control, samples.reshape(-1, 3), atol=1e-12)

    def test_join_with_rotated_quad_and_feature_boundary(self):
        v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]])
        q = np.array([[0, 1, 2, 3], [4, 5, 2, 1]])
        ids = np.array([[0, 1, 2, 3], [4, 5, 1, 6]])

        def patches():
            return np.array([grid(v[row], np.zeros((4, 3)), np.zeros(3)) for row in q])

        spans = list(strips(q, ids, patches(), ["", ""]))
        self.assertEqual(len(spans), 1)
        lft, rgt = [np.rot90(patches()[c], -r) for c, r in spans[0]]
        np.testing.assert_allclose(lft[-1], rgt[0])
        self.assertEqual(len(list(strips(q, ids, patches(), ["", "CYLINDER_CANDIDATE_001"]))), 2)
        v[4:, 2] = 1
        self.assertEqual(len(list(strips(q, ids, patches(), ["", ""]))), 2)

    def test_partial_arcs_and_tapers(self):
        axis = np.array([0.0, 0.0, 1.0])
        theta = np.linspace(0, np.pi, 40)
        normals = np.column_stack([np.sin(theta), np.cos(theta), np.zeros(len(theta))])
        pts = np.concatenate([normals, normals + axis])
        self.assertIsNone(fit_circle(pts, np.tile(normals, (2, 1)), axis))
        ring = np.concatenate([normals, -normals])
        pts = np.concatenate([ring, ring * 1.09 + axis])
        self.assertIsNone(fit_circle(pts, np.tile(ring, (2, 1)), axis))

    def test_arbitrary_axis_candidate(self):
        m = trimesh.creation.cylinder(radius=5, height=12, sections=96)
        m.apply_transform(trimesh.transformations.rotation_matrix(0.55, [1, 0.5, 0.3]))
        records, codes = approximate_cylinders(m)
        self.assertEqual(len(records), 1)
        self.assertFalse(records[0]["weak"])
        self.assertAlmostEqual(records[0]["radius_mm"], 5, delta=0.01)
        self.assertEqual(np.count_nonzero(codes), 192)
        self.assertFalse(approximate_cylinders(trimesh.creation.icosphere(3))[0])


@unittest.skipUnless(find_spec("OCP") and find_spec("igl"), "optional CAD dependencies missing")
class DesignTests(unittest.TestCase):
    def test_bores_and_boss(self):
        cube = trimesh.creation.box([36, 20, 10])
        cylinder = trimesh.creation.cylinder(radius=3, height=10, sections=48)
        cylinder.apply_translation([4, 0, 5])
        boss = trimesh.boolean.union([cube, cylinder])
        _, meta = export_step(boss.export(file_type="stl"), cad=True)
        self.assertEqual(meta["feature_counts"], {"cylinder": 1})
        part = trimesh.boolean.difference([cube, cylinder])
        r = Result(part, {}, [])
        step = r.add_step(cad=True)
        self.assertEqual(r.report["step"]["feature_counts"], {"blind_hole": 1})
        records = list(csv.DictReader(io.StringIO(r.files["cad-features.csv"].decode("utf-8-sig"))))
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertAlmostEqual(float(record["diameter_mm"]), 6, places=5)
        self.assertAlmostEqual(float(record["depth_mm"]), 5, places=5)
        for tag in record["step_faces"].split():
            self.assertIn(f"{tag}=ADVANCED_FACE('{record['id']}'".encode(), step)
        r.add_step()
        self.assertNotIn("cad-features.csv", r.files)

    def test_rotated_rectangular_hole(self):
        block = trimesh.creation.box([26, 24, 6])
        hole = trimesh.creation.box([7, 9, 16])
        part = trimesh.boolean.difference([block, hole])
        part.apply_transform(trimesh.transformations.rotation_matrix(0.18, [0.3, 0.1, 0.2]))
        _, meta = export_step(part.export(file_type="stl"), cad=True)
        self.assertEqual(meta["feature_counts"], {"through_hole": 1})
        rec = meta["features"][0]
        self.assertEqual(rec["profile"], "rectangular")
        np.testing.assert_allclose(rec["size_mm"], [7, 9], atol=1e-5)
        self.assertAlmostEqual(rec["depth_mm"], 6, places=5)

    def test_quarter_rounds(self):
        # Extrude a rounded rectangle with four tangent fillets.
        theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        xy = 2 * np.stack([np.cos(theta), np.sin(theta)], axis=1)
        corners = np.array([[i, j] for i in (-6, 6) for j in (-3, 3)])
        pairs = (xy[None] + corners[:, None]).reshape(-1, 2)
        mesh = trimesh.convex.convex_hull(
            np.vstack([np.column_stack([pairs, np.full(len(pairs), z)]) for z in (-2, 2)])
        )
        _, meta = export_step(mesh.export(file_type="stl"), cad=True)
        self.assertEqual(meta["feature_counts"], {"fillet": 4})
        for item in meta["features"]:
            self.assertAlmostEqual(item["radius_mm"], 2, places=5)

    def test_persistent_inversion_rejected(self):
        mesh = trimesh.creation.icosphere(2, radius=7)
        with patch("fourview.cad.detect_inversions", return_value={"unresolved"}):
            _, meta = export_step(mesh.export(file_type="stl"), cad=True)
        self.assertEqual(meta["method"], "fallback")
