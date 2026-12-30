"""Optional, topology-checked CAD surface export for all reconstruction profiles."""

import io
from collections import Counter

import numpy as np

from .analytic import build_analytic
from .cad_patches import patch_key
from .freeform import prepare_smooth


def require_cad():
    try:
        import igl
        from OCP.STEPControl import STEPControl_Reader
    except (ImportError, OSError) as exc:
        raise ValueError(
            "CAD曲面出力には追加ライブラリが必要です。python -m pip install -r requirements-cad.txt を実行してください。"
        ) from exc
    if not hasattr(igl, "qslim") or not hasattr(STEPControl_Reader, "ReadStream"):
        raise ValueError("requirements-cad.txt のバージョンを確認してください。")


def detect_inversions(shape):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.GeomAbs import GeomAbs_BSplineSurface
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    # Some trims can pass BRepCheck but induce reversed facets during CAD
    # tessellation. Compare winding to area-weighted orientation of each face.
    mesh = BRepMesh_IncrementalMesh(shape, 0.002, False, 0.09, False)
    if not mesh.IsDone():
        raise ValueError("CAD face meshing failed")
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    flats = set()
    while ex.More():
        face = TopoDS.Face_s(ex.Current())
        ex.Next()
        surface = BRepAdaptor_Surface(face)
        if surface.GetType() != GeomAbs_BSplineSurface:
            continue
        t = BRep_Tool.Triangulation_s(face, TopLoc_Location())
        if not t:
            raise ValueError("missing CAD triangulation")
        v = np.array([t.Node(i + 1).Coord() for i in range(t.NbNodes())])
        f = np.array([t.Triangle(i + 1).Get() for i in range(t.NbTriangles())]) - 1
        cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        normal = cross.sum(0)
        if np.any(cross @ normal < 0.05 * np.linalg.norm(normal) * np.linalg.norm(cross, axis=1)):
            patch = surface.BSpline()
            for i in range(1, patch.NbUPoles() - 1, 2):
                flats.add(patch_key([patch.Pole(u, j).Coord() for u in (i, i + 2) for j in (1, 3)]))
    return flats


def read_solid(data, expected_euler, rejected=None):
    """Read the actual STEP, including inferred trim curves and edge orientations."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import (
        TopAbs_EDGE,
        TopAbs_FACE,
        TopAbs_SHELL,
        TopAbs_SOLID,
        TopAbs_VERTEX,
        TopAbs_WIRE,
    )
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedMapOfShape

    reader = STEPControl_Reader()
    if (
        reader.ReadStream("Fourview3D.step", io.BytesIO(data)) != IFSelect_RetDone
        or reader.TransferRoots() != 1
    ):
        raise ValueError("STEP import failed")
    shape = reader.OneShape()

    def entities(k):
        index = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(shape, k, index)
        return index

    if (
        shape.IsNull()
        or entities(TopAbs_SOLID).Extent() != 1
        or entities(TopAbs_SHELL).Extent() != 1
    ):
        raise ValueError("not a single solid")
    if not BRepCheck_Analyzer(shape).IsValid():
        raise ValueError("invalid CAD solid")
    if rejected is not None:
        bad = detect_inversions(shape)
        if bad:
            rejected.update(bad)
            return None
    faces = entities(TopAbs_FACE)
    # Each trimming wire beyond the first subtracts one disk from a face.
    euler = (
        entities(TopAbs_VERTEX).Extent()
        - entities(TopAbs_EDGE).Extent()
        + 2 * faces.Extent()
        - entities(TopAbs_WIRE).Extent()
    )
    if euler != expected_euler:
        raise ValueError("changed shell topology")
    types = {"Plane": 0, "Cylinder": 0, "BSplineSurface": 0}
    for i in range(1, faces.Extent() + 1):
        f = TopoDS.Face_s(faces.FindKey(i))
        name = BRepAdaptor_Surface(f).GetType().name.removeprefix("GeomAbs_")
        types[name] = types.get(name, 0) + 1
    prop = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, prop)
    volume = prop.Mass()
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    bounds = np.array(box.Get()).reshape(2, 3)
    if not np.isfinite(bounds).all() or not np.isfinite(volume) or volume <= 0:
        raise ValueError("invalid volume or bounds")
    return (
        shape,
        bounds,
        dict(
            format="AP214 ADVANCED_BREP",
            unit="mm",
            checked=True,
            faces=faces.Extent(),
            surfaces=types,
            size_mm=np.ptp(bounds, axis=0).tolist(),
            volume_mm3=volume,
        ),
    )


def inspect_solid(source, data, rejected=None):
    result = read_solid(data, source.euler_number, rejected)
    if result is None:
        return None
    _, bounds, info = result
    volume = info["volume_mm3"]
    shift = float(np.max(abs(bounds - source.bounds)))
    change = float(100 * (volume / source.volume - 1))
    if (
        not np.isfinite(bounds).all()
        or not np.isfinite(change)
        or abs(change) > 2
        or shift > 0.004 * max(source.extents)
    ):
        raise ValueError("CAD dimensions or volume changed too much")
    return dict(
        info,
        max_bound_shift_mm=shift,
        volume_change_pct=change,
        triangles_before=len(source.faces),
    )


def fit_cad(source, quality, *, capture=None):
    """Use analytic trims on regular solids and bounded spline patches elsewhere."""
    target = 8100 if quality == "fine" else 5200
    # Avoid classifying hundreds of thousands of sampled triangles as planes.
    analytic = len(source.faces) <= 16000
    for method in ["analytic", "spline"] if analytic else ["spline"]:
        try:
            if method == "analytic":
                data, details = build_analytic(source)
                n = len(source.faces)
                meta = inspect_solid(source, data)
            else:
                encode, n = prepare_smooth(source, target)
                rejected = Counter()
                for _ in range(3):
                    data, details, geometry = encode(rejected)
                    meta = inspect_solid(source, data, rejected)
                    if meta is not None:
                        break
                if meta is None:
                    continue
            if capture is not None:
                if method == "analytic":
                    geometry = dict(vertices=source.vertices, faces=source.faces)
                capture.update(method=method, geometry=geometry, euler=int(source.euler_number))
            return data, dict(meta, **details, method=method, quality=quality, control_triangles=n)
        except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError):
            # Never return an advanced solid that failed import or topology checks.
            continue
    return None
