"""Fit a standing clothed model to three to five photographs using contour derivatives."""

import cv2 as cv
import numpy as np

from ..capture import ViewGeometry
from ..geometry import (
    active,
    camera,
    optimize,
    project_view,
    projection_terms,
    view_jacobian,
)
from .skeleton import Form, warp


class Photo(ViewGeometry):
    def __init__(self, im, angle):
        self.angle = angle
        super().__init__(im, camera(-90 + angle, 0.0))
        self.q = self.sample(460)
        v, u = np.nonzero(self.mask)
        self.h = np.ptp(v) + 1.0
        hip = np.median(u[(v > v.min() + 0.45 * self.h) & (v < v.min() + 0.57 * self.h)])
        self.center = np.r_[hip, (v.min() + v.max()) * 0.5]
        self.mag = self.h / 1700
        # Penalise protrusions beyond the observed silhouette as well as gaps.
        dt = cv.distanceTransform(1 - self.mask, cv.DIST_L2, 5)
        self.dt = np.stack(
            [dt, cv.Sobel(dt, -1, 1, 0, scale=0.125), cv.Sobel(dt, -1, 0, 1, scale=0.125)], 2
        )
        self.loose = bool(np.ptp(u) / self.h < 0.35 or np.ptp(u) / self.h > 0.89)


def project(x, o, p, k):
    return project_view(warp(x, p[6:]), o, p, k, depth=True)


def residual(body, xyz, o, p, k):
    R, dR, m, q, den, u = projection_terms(warp(xyz, p[6:]), o.base, p, k, o.dim, phase_shift=False)
    err, ij = active(u + o.c, body.poly, o.q)
    xy = (u + o.c).astype("f")
    sample = cv.remap(o.dt, xy[:, None, :], None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)[:, 0]
    # One extreme per ring / ellipsoid, with a one-pixel raster tolerance.
    pick = np.array([r[sample[r, 0].argmax()] for r in body.rings])
    outer = sample[pick].copy()
    weight = 2.6
    outer[:, 0] -= 1.05
    outer[outer[:, 0] < 0, :] = 0.0
    err = np.vstack([err, np.c_[outer * weight, np.zeros(len(pick))]])
    ij = np.vstack([ij, np.c_[pick, pick]])
    vi = ij.ravel()
    w = np.column_stack([1.0 - err[:, 3], err[:, 3]]).ravel()
    D = np.repeat(err[:, 1:3], 2, axis=0) * w[:, None] / den[vi]
    dot = (D * u[vi]).sum(1)
    grad = np.column_stack([D, dot * k / o.dim])
    world = grad @ (R * m)
    X, J, M = warp(xyz[vi], p[6:], True)
    mat = np.empty((len(vi), body.n + 13))
    G = np.einsum("ni,nij->nj", world, J)
    mat[:, : body.n] = np.einsum("ni,nij->nj", G, body.deriv[vi])
    mat[:, body.n] = dot * q[vi, 2] / o.dim
    for j, r in enumerate(dR):
        mat[:, body.n + 1 + j] = (grad * (X @ (r * m).T)).sum(1)
    mat[:, body.n + 4] = (grad * q[vi]).sum(1)
    mat[:, body.n + 5 : body.n + 7] = D
    mat[:, body.n + 7 :] = np.einsum("ni,nij->nj", world, M)
    return err[:, 0], mat[::2] + mat[1::2]


class Fitter:
    def __init__(self, images, angles, articulated=True):
        assert len(angles) == len(images) and 3 <= len(images) <= 5
        self.body = b = Form()
        self.obs = [Photo(im, a) for im, a in zip(images, angles)]
        n = self.n = b.n
        self.initial = np.r_[np.zeros(n), 0.51]
        self.lo = np.r_[b.bounds[0], 0.23]
        self.hi = np.r_[b.bounds[1], 1.35]
        wt = np.r_[np.ones(n) * 1.65, 6.0]
        for i, o in enumerate(self.obs):
            p = np.r_[0.0, 0.0, 0.0, np.log(o.mag), o.center - o.c, np.zeros(6)]
            self.initial = np.r_[self.initial, p]
            swing = (
                np.array([85.0, 85.0, 130.0, 130.0, 110.0, 110.0])
                if i and articulated
                else np.zeros(6) + 0.001
            )
            lim = np.r_[0.265, 0.27, 0.245, 0.17, o.h * 0.12, o.h * 0.12, swing]
            self.lo = np.r_[self.lo, p - lim]
            self.hi = np.r_[self.hi, p + lim]
            wt = np.r_[wt, 15, 15, 32, 28, 25 / o.h, 25 / o.h, 0.072, 0.072, 0.049, 0.049, 0.073, 0.073]
        self.penalty = np.vstack([np.diag(wt), np.pad(b.reg * 1.2, ((0, 0), (0, len(wt) - n)))])
        if len(images) >= 3:
            # Anchor the average movement in depth, weakly observed from the front.
            drift = np.zeros((3, len(wt)))
            for i in range(1, len(images)):
                j = n + 1 + 12 * i + 6
                drift[0, j] = 0.09
                drift[1, j + 2] = drift[2, j + 3] = 0.032
            sync = np.zeros((len(images) - 1, len(wt)))
            for i in range(1, len(images)):
                j = n + 1 + 12 * i + 6
                sync[i - 1, j + 2 : j + 4] = [0.038, -0.038]
            self.penalty = np.vstack([self.penalty, drift, sync])
        self.cached = None

    def compute(self, x):
        if self.cached is not None and np.array_equal(self.cached[0], x):
            return self.cached[1:]
        b = self.body
        n = self.n
        pts = b.points(x[:n])
        errs = []
        js = []
        stats = []
        for j, o in enumerate(self.obs):
            a = n + 1 + 12 * j
            e, d = residual(b, pts, o, x[a : a + 12], x[n])
            mat = view_jacobian(d, len(x), n + 1, a, span=12)
            errs.append(e * 0.25 / o.mag)
            js.append(mat * 0.25 / o.mag)
            stats.append(float(np.sqrt(np.mean(e[: len(o.q)] ** 2)) / o.h))
        self.stats = stats
        self.cached = (
            x.copy(),
            np.r_[np.concatenate(errs), self.penalty @ (x - self.initial)],
            np.vstack([*js, self.penalty]),
        )
        return self.cached[1:]

    def fit(self, steps=32):
        def solve(x, f, n):
            return optimize(self.compute, x, (self.lo, self.hi), n, scale=f, ftol=3e-5)

        # Keep limb motion close to zero while estimating the common shape.
        # Otherwise a moving arm can absorb the error of a poor initial camera.
        save = self.penalty
        self.penalty = save.copy()
        for i in range(1, len(self.obs)):
            j = self.n + 1 + 12 * i + 6
            self.penalty[:, j : j + 6] *= 6.0
        self.cached = None
        try:
            coarse = solve(self.initial, 6.0, min(12, steps))
        finally:
            self.penalty = save
            self.cached = None
        final = solve(coarse.x, 1.55, steps)
        self.compute(final.x)
        iterations = coarse.nfev + final.nfev
        # An inconsistent view can be trapped on the wrong limb. Retry with
        # free movement from the start and compare identical final objectives.
        if max(self.stats) > 1.6 * max(1.0e-8, np.median(self.stats)):
            alternate = solve(self.initial, 6.0, min(9, steps))
            retry = solve(alternate.x, 1.55, steps)
            iterations += alternate.nfev + retry.nfev
            if retry.cost < final.cost:
                final = retry
            self.compute(final.x)
        self.s = final.x[: self.n]
        self.k = float(final.x[self.n])
        self.cams = final.x[self.n + 1 :].reshape(-1, 12)
        self.nodes = self.body.nodes_at(self.s)
        self.cost = float(final.cost)
        self.iterations = iterations
        return self
