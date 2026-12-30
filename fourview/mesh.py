"""Implicit surfaces, unit transforms and final binary STL validation."""

import io

import numpy as np
import trimesh
from skimage.measure import marching_cubes


def isosurface(field, step, *, ascending=False):
    v, t, _, _ = marching_cubes(
        field,
        0.0,
        spacing=(step,) * 3,
        allow_degenerate=False,
        gradient_direction="ascent" if ascending else "descent",
    )
    return v, t


def fit_size(mesh, size, axis, *, center=False, ground=False):
    origin = mesh.bounds.mean(0) if center else np.zeros(3)
    if ground:
        origin[2] = mesh.bounds[0, 2]
    factor = size / (max(mesh.extents) if axis is None else mesh.extents[axis])
    if center or ground:
        mesh.apply_translation(-origin)
    mesh.apply_scale(factor)
    return origin, factor


def verify(m):
    if not (m.is_volume and m.body_count == 1 and (m.area_faces > 0).all()):
        raise ValueError("閉じた単一の立体を生成できません。背景、向き、離れた部分を確認してください。")


def checked_stl(m, *, repair=False):
    """Check the actual float32 output. Only remove collapsed faces if allowed."""
    binary = m.export(file_type="stl")
    test = trimesh.load(io.BytesIO(binary), file_type="stl")
    if repair and not (test.is_volume and test.body_count == 1):
        test.update_faces((np.diff(np.sort(test.faces, axis=1), axis=1) > 0).all(1))
        test.remove_unreferenced_vertices()
        m = test
        binary = m.export(file_type="stl")
        test = trimesh.load(io.BytesIO(binary), file_type="stl")
    verify(test)
    if not np.allclose(test.extents, m.extents, rtol=0, atol=0.001):
        raise ValueError("STLの寸法が変わりました。")
    return m, binary, test


def printable(mesh):
    return checked_stl(mesh, repair=True)[0]


def stl_check(mesh):
    return checked_stl(mesh)[1:]
