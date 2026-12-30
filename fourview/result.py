"""One return type for the Python API, CLI and local browser application."""

import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh


def archive(files):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for name, contents in files.items():
            z.writestr(name, contents)
    return data.getvalue()


@dataclass
class Result:
    mesh: trimesh.Trimesh
    report: dict
    views: list
    files: dict = field(default_factory=dict)
    colors: np.ndarray | None = None

    def __post_init__(self):
        # Retain established names for existing slicers and study scripts.
        is_figure = "figure.stl" in self.files
        if not is_figure:
            self.files["model.stl"] = self.mesh.export(file_type="stl")
        self.write_report()

    def write_report(self):
        name = "report.json" if "figure.stl" in self.files else "decision.json"
        self.files[name] = json.dumps(
            self.report, ensure_ascii=False, indent=2, allow_nan=False
        ).encode()

    @property
    def stl(self):
        return self.files["figure.stl" if "figure.stl" in self.files else "model.stl"]

    @property
    def step(self):
        return self.files.get("figure.step" if "figure.stl" in self.files else "model.step")

    def add_step(self, tolerance=0.0, *, cad=False):
        """Add or replace the STEP and its metadata without redoing reconstruction."""
        from .step import export_step

        name = "figure.step" if "figure.stl" in self.files else "model.step"
        capture = {}
        data, info = export_step(self.stl, tolerance, cad=cad, _capture=capture)
        if capture:
            from .parametric import MODEL, dump, parameter_csv, project_from_fit

            project = project_from_fit(capture, info)
            self.files[MODEL] = dump(project)
            self.files["parameters.csv"] = parameter_csv(project)
            info["parameters"] = project["values"]
        else:
            self.files.pop("model.fvparam.json", None)
            self.files.pop("parameters.csv", None)
        if info.get("features"):
            from .cad_features import feature_csv

            self.files["cad-features.csv"] = feature_csv(info["features"])
        else:
            self.files.pop("cad-features.csv", None)
        self.files[name] = data
        self.report["step"] = dict(file=name, **info)
        self.write_report()
        return data

    @property
    def status(self):
        return self.report["status"]

    @property
    def used(self):
        return len(self.views)

    def save(self, dest):
        dest = Path(dest)
        if any((dest / k).exists() for k in self.files):
            raise ValueError("出力先に同名のファイルがあります。別のフォルダーを指定してください。")
        for k, v in self.files.items():
            p = dest / k
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as f:
                f.write(v)

    def zip(self):
        return archive(self.files)
