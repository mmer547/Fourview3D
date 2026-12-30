"""Optional, topology-checked CAD surface export for all reconstruction profiles."""

import io

import numpy as np

from .analytic import build_analytic
from .freeform import build_smooth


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


def inspect_solid(source, data):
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
    faces = entities(TopAbs_FACE)
    # Each trimming wire beyond the first subtracts one disk from a face.
    euler = (
        entities(TopAbs_VERTEX).Extent()
        - entities(TopAbs_EDGE).Extent()
        + 2 * faces.Extent()
        - entities(TopAbs_WIRE).Extent()
    )
    if euler != source.euler_number:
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
        format="AP214 ADVANCED_BREP",
        unit="mm",
        checked=True,
        faces=faces.Extent(),
        surfaces=types,
        size_mm=np.ptp(bounds, axis=0).tolist(),
        volume_mm3=volume,
        max_bound_shift_mm=shift,
        volume_change_pct=change,
        triangles_before=len(source.faces),
    )


def fit_cad(source, quality):
    """Use analytic trims on regular solids and bounded spline patches elsewhere."""
    target = 8100 if quality == "fine" else 5200
    # Avoid classifying hundreds of thousands of sampled triangles as planes.
    analytic = len(source.faces) <= 16000
    for method in ["analytic", "spline"] if analytic else ["spline"]:
        try:
            if method == "analytic":
                data = build_analytic(source)
                n = len(source.faces)
            else:
                data, n = build_smooth(source, target)
            meta = inspect_solid(source, data)
            return data, dict(meta, method=method, quality=quality, control_triangles=n)
        except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError):
            # Never return an advanced solid that failed import or topology checks.
            continue
    return None
