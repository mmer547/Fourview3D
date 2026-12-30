"""Geometry of the printable Fourview3D board. All distances are in mm.

The origin is the centre cross. X points right, Y towards 03 REAR, Z up.
OpenCV poses map world to camera with positive depth in front of the lens.
"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares

DICTIONARY = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
LOCATIONS = ((-85, 62), (0, 62), (85, 62), (85, 0), (85, -62), (0, -62), (-85, -62), (-85, 0))
SIDE = 24.0


def corners(i):
    return np.array(LOCATIONS[i]) + np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]]) * (SIDE / 2)


def detect_corners(image):
    """Return only known, unique ids. Low-angle photos need larger adaptive windows."""
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY) if image.ndim == 3 else image
    p = cv.aruco.DetectorParameters()
    p.adaptiveThreshWinSizeMax = 81
    p.adaptiveThreshWinSizeStep = 6
    p.minMarkerPerimeterRate = 0.018
    p.polygonalApproxAccuracyRate = 0.045
    p.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 4
    p.minDistanceToBorder = 2
    ar = cv.aruco.ArucoDetector(DICTIONARY, p)
    observed = {}
    # A fixed threshold can recover a defocused black border missed by local thresholds.
    for layer in (gray, cv.threshold(gray, 0, 255, cv.THRESH_OTSU)[1]):
        pts, ids, _ = ar.detectMarkers(layer)
        if ids is None:
            continue
        for poly, raw in zip(pts, ids.ravel()):
            index = int(raw)
            if index >= len(LOCATIONS) or cv.contourArea(poly) < 100:
                continue
            quad = poly.reshape(4, 2).astype(float)
            if index in observed and np.max(np.abs(observed[index] - quad)) > 10:
                raise ValueError("同じ番号のマーカーが重複しています。台紙を1枚だけ写してください。")
            observed.setdefault(index, quad)
        if len(observed) == len(LOCATIONS):
            break
    # One channel can preserve a blurred border lost to luma conversion.
    # Keep all subpixel measurements already obtained on the reference layer.
    if image.ndim == 3 and len(observed) < 4:
        for index, quad in detect_corners(image[:, :, 0]).items():
            observed.setdefault(index, quad)
    return observed


def correspondence(tags):
    indices = sorted(tags)
    return np.vstack([corners(i) for i in indices]), np.vstack([tags[i] for i in indices]).astype(float)


def homography(tags, shape):
    if not tags:
        raise ValueError("台紙のマーカーを検出できません。")
    xy, uv = correspondence(tags)
    tol = max(2.0, max(shape) * 0.003)
    H, _ = cv.findHomography(xy, uv, cv.RANSAC, tol)
    if H is None:
        raise ValueError("マーカーの配置が不正です。")
    residual = np.linalg.norm(cv.perspectiveTransform(xy[None], H)[0] - uv, axis=1).reshape(-1, 4)
    good = {
        i: tags[i]
        for i, r in zip(sorted(tags), residual)
        if np.median(r) < tol * 1.5 and r.max() < tol * 3
    }
    # With only four separated tags RANSAC can overfit a subset of corners.
    # Recover coverage only if a single least-squares map explains EVERY tag.
    if len(tags) >= 4 and len(good) < len(tags):
        joint, _ = cv.findHomography(xy, uv, 0)
        if joint is not None and np.isfinite(joint).all():
            errors = np.linalg.norm(cv.perspectiveTransform(xy[None], joint)[0] - uv, axis=1)
            if errors.max() <= 2 * tol and np.median(errors) <= tol:
                return tags, joint
    if not good or len(good) * 2 < len(tags):
        raise ValueError("マーカーの配置が台紙と一致しません。")
    xy, uv = correspondence(good)
    H, _ = cv.findHomography(xy, uv, 0)
    if H is None or not np.isfinite(H).all():
        raise ValueError("台紙の姿勢を推定できません。")
    return good, H


def focal_ratio(H, shape):
    """Two orthogonal axes of equal metric scale, centred principal point, square pixels."""
    c = principal(shape)
    a, b = (H[:, :2]).T.copy()
    a[:2] -= a[2] * c
    b[:2] -= b[2] * c
    lhs = np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
    rhs = np.array([a[:2] @ b[:2], a[:2] @ a[:2] - b[:2] @ b[:2]])
    f = np.sqrt(max(0, -lhs @ rhs / max(1.0e-24, lhs @ lhs)))
    return f / max(shape)


def principal(shape):
    return (np.array(shape[::-1]) - 1) * 0.5


@dataclass
class Camera:
    shape: tuple
    tags: dict
    f: float
    R: np.ndarray
    t: np.ndarray
    error: float
    anchor: bool

    @property
    def eye(self):
        return -self.R.T @ self.t

    @property
    def P(self):
        x, y = principal(self.shape)
        return np.array([[self.f, 0, x], [0, self.f, y], [0, 0, 1]]) @ np.column_stack((self.R, self.t))

    def project(self, xyz):
        q = np.asarray(xyz) @ self.R.T + self.t
        return principal(self.shape) + self.f * q[..., :2] / q[..., 2:]

    def pose(self):
        # Fourview uses decreasing depth along its third camera axis.
        return {
            "rotation": (self.R * [[1], [1], [-1]]).tolist(),
            "center_px": self.project(np.zeros(3)).tolist(),
            "px_per_mm": float(self.f / self.t[2]),
            "focal_px": float(self.f),
        }


def solve(tags, shape, ratio, anchor, *, fixed=False):
    xy, uv = correspondence(tags)
    xyz = np.column_stack((xy, np.zeros(len(xy))))
    c = principal(shape)
    f = max(shape) * ratio
    K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1]])
    # IPPE has two possible solutions for a plane. Refine both on real image coordinates.
    _, rr, tt, _ = cv.solvePnPGeneric(xyz, uv, K, None, flags=cv.SOLVEPNP_IPPE)
    solutions = []
    for r, t in zip(rr, tt):
        if not np.isfinite(np.r_[r, t]).all() or t[2, 0] <= 0:
            continue

        def residual(p):
            q = xyz @ cv.Rodrigues(p[:3])[0].T + p[3:6]
            d = c + f * (1.0 if fixed else np.exp(p[6])) * q[:, :2] / np.maximum(q[:, 2:], 1) - uv
            return np.r_[d.ravel(), p[6] / (0.025 if anchor else 0.008)]

        fitted = least_squares(
            residual,
            np.r_[r.ravel(), t.ravel(), 0.0],
            loss="soft_l1",
            f_scale=2,
            max_nfev=60,
            x_scale="jac",
        ).x
        R = cv.Rodrigues(fitted[:3])[0]
        err = float(np.sqrt(np.mean(np.sum(residual(fitted)[:-1].reshape(-1, 2) ** 2, axis=1))))
        cam = Camera(
            shape, tags, float(f if fixed else f * np.exp(fitted[6])), R, fitted[3:6], err, anchor
        )
        if (
            cam.eye[2] > 0
            and cam.t[2] > 25
            and (xyz @ R[2] + cam.t[2]).min() > 0
            and 0.3 < cam.f / max(shape) < 5
        ):
            # A cropped shot of a single square can give a plausible but remote mirrored pose.
            delta = np.linalg.norm((cam.project(np.zeros(3)) - c) / np.array(shape[::-1]))
            solutions.append((err + max(0, delta - 0.45) * 10, cam))
    if not solutions:
        raise ValueError("台紙を斜め上から撮影してください。")
    best = min(solutions, key=lambda v: v[0])[1]
    if best.error > max(3.0, max(shape) * 0.0045):
        raise ValueError("マーカー角の投影誤差が大きすぎます。")
    return best


def calibrate(observations, shapes, *, focal=None):
    """Infer a normalised focal length from wide baselines before solving sparse frames."""
    prepared = []
    estimates = []
    for index, (tags, shape) in enumerate(zip(observations, shapes, strict=True)):
        try:
            good, H = homography(tags, shape)
        except ValueError as e:
            raise ValueError(f"{index + 1}枚目　{e}") from e
        xy, _ = correspondence(good)
        span = np.ptp(xy, axis=0)
        ratio = focal_ratio(H, shape)
        # Reject frontoparallel planes as focal calibration anchors.
        tilt = (
            np.linalg.norm(H[2, :2])
            * max(shape)
            / max(np.linalg.norm(H[:2, 0]), np.linalg.norm(H[:2, 1]), 1.0e-9)
        )
        anchor = (
            len(good) >= 4 and min(span) > 75 and max(span) > 110 and 0.35 < ratio < 4 and tilt > 0.10
        )
        if anchor:
            estimates.append(ratio)
        prepared.append((good, shape, anchor))
    if focal is None:
        if not estimates:
            raise ValueError(
                "少なくとも1枚は台紙を斜め上から、縦横に離れた4個以上のマーカーと一緒に撮影してください。"
            )
        shared = float(np.median(estimates))
        if max(estimates) / min(estimates) > 1.24:
            raise ValueError("焦点距離が写真間で一致しません。レンズとズームを固定してください。")
    else:
        shared = float(focal)
        if not 0.3 < shared < 5:
            raise ValueError("焦点距離が不正です。")
    cameras = []
    for i, (tags, shape, anchor) in enumerate(prepared):
        try:
            cameras.append(
                solve(tags, shape, shared, anchor and focal is None, fixed=focal is not None)
            )
        except ValueError as e:
            raise ValueError(f"{i + 1}枚目　{e}") from e
    return cameras
