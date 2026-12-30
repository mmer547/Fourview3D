"""Optional FreeCAD 1.0 bridge. Only an explicit per-session bind enables rebuilds."""

import base64
import json
import os
import re
import subprocess
import tempfile
import zlib
from pathlib import Path

import FreeCAD as App
import Part


def properties(payload):
    if payload.get("schema") != "fourview3d/parametric/1":
        raise ValueError("Fourview3Dの寸法モデルを指定してください。")
    for name in payload["values"]:
        if not re.fullmatch(
            r"(model\.scale|[A-Z0-9_]+\.(width|height|radius|depth|diameter|pitch))", name
        ):
            raise ValueError("不正な寸法名です。")
        yield name, "FV_" + name.replace(".", "_")


def read_shape(path):
    shape = Part.read(str(path))
    if len(shape.Solids) != 1 or not shape.isValid():
        raise ValueError("FreeCADでソリッドを読み込めません。")
    return shape


def settings():
    root = Path(__file__).resolve().parents[2]
    python = Path(os.environ.get("FOURVIEW3D_PYTHON", ""))
    if (
        not python.is_absolute()
        or not python.is_file()
        or not (root / "fourview" / "__main__.py").is_file()
    ):
        raise ValueError("FOURVIEW3D_PYTHON にFourview3D用Pythonの絶対パスを指定してください。")
    return str(python), root


def run(payload):
    python, root = settings()
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        project = folder / "input.json"
        project.write_bytes(payload)
        # No command line options, module names or file paths come from the document.
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
        result = subprocess.run(
            [
                python,
                "-E",
                "-s",
                "-m",
                "fourview",
                "rebuild",
                str(project),
                "--out",
                str(folder / "out"),
            ],
            cwd=root,
            env=env,
            capture_output=True,
            timeout=600,
        )
        if result.returncode:
            raise ValueError(result.stderr.decode("utf-8", "replace")[-500:])
        return read_shape(folder / "out" / "model.step")


class Feature:
    active = False

    def dumps(self):
        return None

    def loads(self, state):
        self.active = False

    def execute(self, obj):
        if not self.active:
            return
        data = json.loads(zlib.decompress(base64.b64decode(obj.FVSource)))
        values = {}
        for name, prop in properties(data):
            val = getattr(obj, prop)
            values[name] = float(val if name == "model.scale" else val.Value)
        previous = json.loads(obj.FVApplied)
        if values == previous:
            return
        data["values"] = values
        shape = run(json.dumps(data, allow_nan=False).encode())
        placement = obj.Placement
        obj.Shape = shape
        obj.Placement = placement
        obj.FVApplied = json.dumps(values)


def bind(obj):
    """Opt in for the current document and session, after inspecting the source."""
    settings()
    if not obj or not hasattr(obj, "FVSource") or not hasattr(obj, "FVApplied"):
        raise ValueError("Fourview3Dのオブジェクトを指定してください。")
    if App.GuiUp:
        obj.ViewObject.Proxy = 0
    obj.Proxy = Feature()
    obj.Proxy.active = True
    obj.touch()
    obj.Document.recompute()
    return obj


def create(project, step=None):
    """Create an editable FeaturePython object. Pass a matching STEP to avoid a second fit."""
    settings()
    content = Path(project).read_bytes()
    data = json.loads(content)
    props = list(properties(data))
    shape = read_shape(step) if step else run(content)
    doc = App.newDocument("Fourview3D")
    obj = doc.addObject("Part::FeaturePython", "Fourview")
    obj.Label = "Fourview3D"
    for prop in ("FVApplied", "FVSource"):
        obj.addProperty("App::PropertyString", prop, "Fourview3D")
        obj.setEditorMode(prop, 2)
    obj.FVSource = base64.b64encode(zlib.compress(content)).decode()
    obj.FVApplied = json.dumps(data["values"])
    for name, prop in props:
        kind = "Float" if name == "model.scale" else "Length"
        group = "Fourview · " + name.split("_")[0].split(".")[0].title()
        obj.addProperty("App::Property" + kind, prop, group, name)
        setattr(obj, prop, data["values"][name])
    obj.Shape = shape
    return bind(obj)
