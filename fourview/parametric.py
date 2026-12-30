"""Portable, data-only Fourview3D models. Edits always start from the fitted rest pose."""

import csv
import io
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from .cad import read_solid, require_cad
from .cad_features import feature_csv
from .param_analytic import analytic_model, controls, setup
from .param_spline import dimensions, spline_model
from .result import archive
from .step import export_step

SCHEMA = "fourview3d/parametric/1"
MODEL = "model.fvparam.json"


def _json_default(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v))


def dump(payload):
    return json.dumps(
        payload, allow_nan=False, ensure_ascii=False, default=_json_default, separators=(",", ":")
    ).encode("utf-8")


def _describe(capture):
    geometry = capture["geometry"]
    state = None
    if capture["method"] == "analytic":
        state = setup(geometry)
        base = {k: float(value) for k, value, _ in controls(state)}
    elif capture["method"] == "spline":
        if len(geometry["vertices"]) > 50000:
            raise ValueError("制御点が多すぎます。")
        base = dimensions(geometry)
    else:
        raise ValueError("未対応のモデルです。")
    return dict({"model.scale": 1.0}, **base), state


def project_from_fit(capture, info):
    base, _ = _describe(capture)
    return dict(
        schema=SCHEMA, values=base.copy(), defaults=base, quality=info["quality"], **capture
    )


def parameter_csv(model):
    out = io.StringIO(newline="")
    w = csv.writer(out)
    w.writerow(["parameter", "value", "unit", "default", "mode"])
    for key, value in model["values"].items():
        local = key != "model.scale"
        w.writerow(
            [
                key,
                value,
                "mm" if local else "ratio",
                model["defaults"][key],
                "nominal" if local and model["method"] == "spline" else "direct",
            ]
        )
    return out.getvalue().encode("utf-8-sig")


@dataclass
class ParametricResult:
    model: dict
    step: bytes
    report: dict

    @property
    def files(self):
        result = {
            MODEL: dump(self.model),
            "model.step": self.step,
            "parameters.csv": parameter_csv(self.model),
            "cad-report.json": dump(self.report),
        }
        if self.report.get("features"):
            result["cad-features.csv"] = feature_csv(self.report["features"])
        return result

    def save(self, folder):
        folder = Path(folder)
        files = self.files
        if any((folder / name).exists() for name in files):
            raise ValueError("同名ファイルがあります。新しい出力先を指定してください。")
        folder.mkdir(exist_ok=True, parents=True)
        for name, data in files.items():
            with (folder / name).open("xb") as f:
                f.write(data)

    def zip(self):
        return archive(self.files)


def create_model(stl, *, quality="standard"):
    """Fit an STL once. The portable JSON contains the geometry needed for future rebuilds."""
    if quality not in ("standard", "fine"):
        raise ValueError("品質設定を確認してください。")
    capture = {}
    data, info = export_step(stl, cad=quality, _capture=capture)
    if not capture:
        raise ValueError("CAD曲面の検査に通らず、寸法モデルを作れませんでした。")
    return ParametricResult(project_from_fit(capture, info), data, info)


def check_analytic(shape, state):
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer

    # The STEP reader can silently turn a bore into an outside wall after
    # the hole grows past the stock. Check the writer's face order and senses.
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    _, surfaces, _, loops, *_ = state
    for i in loops:
        expected = getattr(surfaces[i], "outer", True)
        if not exp.More() or (exp.Current().Orientation() != TopAbs_REVERSED) != expected:
            raise ValueError("変更で面の向きが変わりました。穴と外壁の位置を確認してください。")
        exp.Next()
    if exp.More():
        raise ValueError("変更で余分な面が発生しました。")

    from OCP.BOPAlgo import BOPAlgo_CheckerSI
    from OCP.TopTools import TopTools_ListOfShape

    args = TopTools_ListOfShape()
    args.Append(shape)
    op = BOPAlgo_CheckerSI()
    op.SetArguments(args)
    op.Perform()
    if op.HasErrors() or op.DS().Interferences().Extent():
        raise ValueError("変更後に面が干渉します。変更量を小さくしてください。")


def tessellate(shape):
    """Tessellate the CAD solid after import, in millimetres."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    if not BRepMesh_IncrementalMesh(shape, 0.002, False, 0.09, False).IsDone():
        raise ValueError("STEPを再分割できません。")
    points = []
    faces = []
    start = 0
    e = TopExp_Explorer(shape, TopAbs_FACE)
    while e.More():
        f = TopoDS.Face_s(e.Current())
        e.Next()
        loc = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(f, loc)
        if not mesh or not mesh.NbTriangles():
            raise ValueError("空の曲面が発生しました。")
        tr = loc.Transformation()
        coords = np.array([mesh.Node(i + 1).Transformed(tr).Coord() for i in range(mesh.NbNodes())])
        tri = np.array([mesh.Triangle(i + 1).Get() for i in range(mesh.NbTriangles())]) + start - 1
        if f.Orientation() == TopAbs_REVERSED:
            tri = tri[:, [0, 2, 1]]
        points.append(coords)
        faces.append(tri)
        start += len(coords)
    return trimesh.Trimesh(np.vstack(points), np.vstack(faces))


def check_edit(shape, state):
    from .native import has_crossing

    if state is not None:
        check_analytic(shape, state)
    mesh = tessellate(shape)
    if not mesh.is_volume or has_crossing(mesh):
        raise ValueError("再分割した形状に交差や開いた境界があります。変更量を小さくしてください。")


def _validate(model, changes):
    if not isinstance(model, dict) or model.get("schema") != SCHEMA:
        raise ValueError("Fourview3Dの寸法モデルを指定してください。")
    geo = model["geometry"]
    if model["quality"] not in ("standard", "fine") or type(model["euler"]) != int:
        raise ValueError("寸法モデルの設定が不正です。")

    def array(key, width, limit=50000, indices=None):
        a = np.asarray(geo[key])
        if not len(a):
            return a
        if (
            a.shape != (len(a), width)
            or len(a) > limit
            or a.dtype.kind not in "iuf"
            or not np.isfinite(a).all()
        ):
            raise ValueError("寸法モデルの配列が不正です。")
        if indices is not None and (a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= indices):
            raise ValueError("寸法モデルの頂点番号が不正です。")
        return a

    n = len(array("vertices", 3))
    if model["method"] == "analytic":
        array("faces", 3, 16000, n)
    elif model["method"] == "spline":
        array("triangles", 3, indices=n)
        array("quads", 4, indices=n)
        edges = array("edges", 2, indices=n)
        array("ids", 4, indices=len(edges))
        array("mid", 3)
        array("center", 3)
        for label in geo["tri_tags"] + geo["quad_tags"]:
            if not re.fullmatch(r"(?:CYLINDER_CANDIDATE_[0-9]{3,6})?", label):
                raise ValueError("不正な設計要素名です。")
        for r in geo["records"]:
            if (
                r["kind"] != "cylinder_candidate"
                or r["side"] not in ("outer", "inner")
                or not 0 < r["radius_mm"] < 1e6
            ):
                raise ValueError("円筒候補が不正です。")
            if not re.fullmatch(r"CYLINDER_CANDIDATE_[0-9]{3,6}", r["id"]):
                raise ValueError("不正な円筒候補名です。")
    base, state = _describe(model)
    if (
        set(model["values"]) != set(base)
        or not isinstance(changes, dict)
        or set(changes) - set(base)
    ):
        raise ValueError("寸法名が一致しません。parameters.csv を確認してください。")
    values = {**model["values"], **changes}
    for key, value in values.items():
        if type(value) not in (float, int) or not 0 < value < 1e6:
            raise ValueError(f"{key} には正の有限な数値を指定してください。")
        if key == "model.scale" and not 0.1 <= value <= 10:
            raise ValueError("全体倍率は0.1～10の範囲で指定してください。")
        if key != "model.scale" and state is None and abs(value / base[key] - 1) > 0.2000001:
            raise ValueError("自由曲面の局所編集は基準値の±20%以内です。")
    return dict(model, defaults=base, values=values), state


def rebuild_model(source, changes=None):
    """Rebuild a saved project with absolute values. Never modify the supplied project."""
    require_cad()
    try:
        if isinstance(source, dict):
            source = dump(source)
        model, state = _validate(json.loads(source), {} if changes is None else changes)
        values = model["values"]
        edited = values != model["defaults"]
        rejected = Counter() if edited and state is None else None
        for _ in range(3):
            if state is not None:
                data, detail = analytic_model(state, values)
            else:
                data, detail = spline_model(model["geometry"], values, model["defaults"], rejected)
            checked = read_solid(data, model["euler"], rejected)
            if checked is not None:
                break
        else:
            raise ValueError("変更後に曲面が折り返します。変更量を小さくしてください。")
        shape, _, meta = checked
        if edited:
            check_edit(shape, state)
        info = dict(
            meta, **detail, method=model["method"], quality=model["quality"], parameters=values
        )
        return ParametricResult(model, data, info)
    except (
        IndexError,
        TypeError,
        KeyError,
        AttributeError,
        ValueError,
        RuntimeError,
        OverflowError,
        ZeroDivisionError,
        np.linalg.LinAlgError,
    ) as exc:
        if isinstance(exc, ValueError) and any(ord(c) > 255 for c in str(exc)):
            raise
        raise ValueError("寸法モデルが不正か、編集した形状が成立しません。") from exc
