"""Analytic gradients, scale consistency, symmetry and projection safeguards."""

import unittest

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from fourview.geometry import A
from fourview.models.car import arch_gap
from fourview.refine import (
    Camera,
    Field,
    Mirror,
    Observation,
    axial_pose,
    coefficients,
    record,
    rotational_axis,
)


class RefinementTests(unittest.TestCase):
    def test_projection_jacobian(self):
        rng = np.random.default_rng(46)
        v = rng.normal(size=(27, 3))
        grad = rng.normal(size=(27, 2))
        for focal in (np.inf, 700.0):
            c = Camera(A[2], 21.0, np.array([11.0, 18.0]), focal)
            J, D = coefficients(c, (v @ c.R.T) * c.m, c.apply(v)[0], grad)

            def eval_residual(x):
                p = c.step(x[:6], x[6])
                return np.sum(p.apply(v + x[7:])[0] * grad, axis=1)

            numerical = np.stack(
                [(eval_residual(d) - eval_residual(-d)) / 2e-6 for d in np.eye(10) * 1e-6], axis=1
            )
            np.testing.assert_allclose(numerical, np.c_[J, D], rtol=1.0e-6, atol=1.0e-7)

    def test_stl_coordinates(self):
        v = np.arange(24.0).reshape(-1, 3)
        origin = np.array([8.0, 11.0, 2.0])
        mask = np.ones((97, 150), np.uint8)
        c = Camera(A[6], 1.1, np.array([-3.0, 5.0]), 480.0)
        scaled = c.normalized(origin, 4.95)
        p = Camera.from_record(record(scaled, (None, mask), A[6]), mask.shape)
        np.testing.assert_allclose(c.apply(v)[0], p.apply(4.95 * (v - origin))[0], atol=1.0e-10)

    def test_symmetry(self):
        m = trimesh.creation.cylinder(radius=1.0, height=4.0, sections=128)
        self.assertEqual(rotational_axis(m), 2)
        self.assertIsNone(rotational_axis(trimesh.creation.box([1.0, 2.0, 3.0])))
        base = A[5]
        c = Camera(base @ Rotation.from_euler("z", 0.65).as_matrix(), 1.0, np.zeros(2), 120.0)
        np.testing.assert_allclose(axial_pose(c, base, 2).R, base, atol=1.0e-12)
        # Do not propagate a large unmatched bulge to the opposite side.
        sphere = trimesh.creation.icosphere(subdivisions=3)
        sphere.vertices[0, 1] = 4.0
        self.assertIsNone(Mirror(sphere, 0.5).delta)

    def test_shared_spline(self):
        rng = np.random.default_rng(32)
        mesh = trimesh.creation.box([1.0, 2.0, 3.0])
        f = Field(mesh, (4, 5, 4), 1.0)
        f.coef = f.tie(rng.normal(size=f.coef.shape))
        v = rng.uniform(-0.5, 0.5, (30, 3))
        d = rng.normal(size=(len(v), 3))
        np.testing.assert_allclose(
            f.jac(v, d) @ f.coef.ravel(), np.sum((f(v) - v) * d, axis=1), atol=1.0e-11
        )
        mirror = np.array([1, -1, 1])
        np.testing.assert_allclose(f(v) * mirror, f(v * mirror), atol=1.0e-11)

    def test_empty_projection(self):
        m = trimesh.creation.box()
        obs = Observation(np.pad(np.ones((20, 20), np.uint8), 40))
        camera = Camera(A[1], 5.0, np.array([200.0, -100.0]), np.inf)
        self.assertIsNone(
            obs.constraint(m, camera, m.vertices, (m.face_adjacency_edges, m.face_adjacency))
        )

    def test_clearance(self):
        self.assertAlmostEqual(arch_gap(5), 0.55)
        self.assertAlmostEqual(arch_gap(7), 0.7)
