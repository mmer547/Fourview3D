"""One local C++ library for visibility, contour queries and volume integration."""

import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def load():
    source = Path(__file__).with_name("geometry.cpp")
    target = source.with_name("_raster.so")
    if not target.exists() or source.stat().st_mtime_ns > target.stat().st_mtime_ns:
        with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
            built = Path(tmp) / target.name
            try:
                subprocess.run(
                    ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(built)],
                    check=True,
                )
            except (FileNotFoundError, subprocess.CalledProcessError) as exc:
                raise RuntimeError("geometry.cpp のビルドに g++ が必要です。") from exc
            built.replace(target)
    return ct.CDLL(str(target))


lib = load()
ptr = ct.c_void_p
lib.scan.argtypes = [ptr, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ptr, ptr]
lib.contours.argtypes = [ptr, ptr, ptr, ct.c_int, ptr, ct.c_int, ptr, ptr]
lib.scan.restype = lib.contours.restype = None


def rasterize(mesh, uv, shape, depth=None):
    h, w = shape
    if depth is None:
        depth = np.zeros(len(uv))
    tri = np.ascontiguousarray(np.column_stack([uv, depth])[mesh.faces], float)
    buf = np.full((h, w), -1.0e9)
    face = np.full((h, w), -1, np.int32)
    lib.scan(tri.ctypes.data, len(tri), w, h, 0, buf.ctypes.data, face.ctypes.data)
    buf[face < 0] = 0
    return buf, face


def mask_overlap(visible, mask, scale=1):
    return float(scale * (visible & (mask > 0)).sum() / (visible | (mask > 0)).sum())


def has_crossing(mesh):
    """Check proper intersections on the triangulated result of an edit."""
    triangles = np.ascontiguousarray(mesh.triangles, dtype=np.float64)
    lib.has_crossing.argtypes = [ptr, ct.c_int]
    lib.has_crossing.restype = ct.c_int
    return bool(lib.has_crossing(triangles.ctypes.data, len(triangles)))
