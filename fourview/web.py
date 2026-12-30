"""Local-only, in-memory client for all Fourview profiles."""

import base64
import gzip
import io
import json
import struct
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from .engine import PROFILES, reconstruct

ROOT = Path(__file__).parent
MAX_UPLOAD = 60_000_000


def b64(data):
    return base64.b64encode(data).decode("ascii")


def thumbnails(r):
    for i, (rgb, mask) in enumerate(r.views):
        key = f"check/{i}.jpg"
        if key in r.files:
            yield "data:image/jpeg;base64," + b64(r.files[key])
        else:
            im = Image.fromarray(rgb)
            im.putalpha(Image.fromarray(mask * 255))
            im.thumbnail((340, 340))
            buffer = io.BytesIO()
            im.save(buffer, format="PNG")
            yield "data:image/png;base64," + b64(buffer.getvalue())
    if "check/holdout.jpg" in r.files:
        yield "data:image/jpeg;base64," + b64(r.files["check/holdout.jpg"])


def preview(mesh, colors):
    # Centre the preview only. STL and GLB keep their original coordinate frames.
    xyz = mesh.vertices - mesh.bounds.mean(0)
    if colors is None:
        colors = np.broadcast_to(np.array([64, 160, 146], np.uint8), xyz.shape)
    blob = struct.pack("<II", len(xyz), len(mesh.faces))
    blob += xyz.astype("<f4").tobytes() + mesh.faces.astype("<u4").tobytes() + colors.tobytes()
    return b64(gzip.compress(blob, compresslevel=2, mtime=0))


def run_request(request):
    target = request["target"]
    photos = request["images"]
    if target not in PROFILES or not isinstance(photos, list) or not 3 <= len(photos) <= 5:
        raise ValueError("対象と3〜5枚の写真を確認してください。")
    if not all(isinstance(v, str) and v for v in photos):
        raise ValueError("選択した写真をすべて指定してください。")
    if sum(map(len, photos)) > MAX_UPLOAD * 4 // 3 + 8:
        raise ValueError("写真の合計を60 MB以下にしてください。")
    params = request["options"]
    if target == "board":
        opts = dict(flip_last=params.get("flip_last") is True)
        for key in ("vehicle", "color", "holdout_last"):
            if key in params:
                opts[key] = params[key]
    elif target == "figure":
        opts = dict(height=float(params["height"]), stature=float(params["stature"]), views=len(photos))
    else:
        opts = dict(length=float(params["length"]), force=params.get("force") is True)
        if target == "objects":
            opts.update(axis=params["axis"], mode=params["mode"])
            if opts["mode"] == "vessel":
                opts.update(wall=float(params["wall"]), bottom=float(params["bottom"]))

    if target != "figure" and "features" in params:
        opts["features"] = params["features"]
    if target != "figure" and "mixed" in params:
        opts["mixed"] = params["mixed"]
    if target in ("objects", "board"):
        for key in ("edges", "hollow"):
            if key in params:
                opts[key] = params[key]

    def source(i):
        if i < len(photos):
            return base64.b64decode(photos[i], validate=True)

    for option in ("step", "step_tolerance", "cad"):
        if option in params:
            opts[option] = params[option]
    r = reconstruct(target, source, **opts)
    return dict(
        model=preview(r.mesh, r.colors),
        checks=list(thumbnails(r)),
        report=r.report,
        used=r.used,
        zip=b64(r.zip()),
        step=b64(gzip.compress(r.step, compresslevel=2, mtime=0)) if r.step else None,
        size=r.mesh.extents.round(2).tolist(),
    )


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob: 'self'; connect-src 'self'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        return self.headers.get("Host") in [
            f"{s}:{self.server.server_port}" for s in ("localhost", "127.0.0.1")
        ]

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, b"{}")
        if self.path == "/":
            config = dict(
                initial=getattr(self.server, "initial", "lens"),
                profiles={k: dict(name=p.name, shots=p.shots) for k, p in PROFILES.items()},
            )
            page = (
                (ROOT / "app.html")
                .read_text()
                .replace("/*CONFIG*/null", json.dumps(config, ensure_ascii=False))
            )
            return self.reply(200, page.encode(), "text/html; charset=utf-8")
        if self.path == "/board.pdf":
            return self.reply(
                200, (ROOT.parent / "docs" / "Fourview3D-A4.pdf").read_bytes(), "application/pdf"
            )
        for key in PROFILES:
            for i in range(5):
                if self.path == f"/example/{key}/{i}" or (
                    key == "board" and self.path == f"/example/vehicle/{i}"
                ):
                    if key == "board":
                        from .board_example import render

                        return self.reply(
                            200,
                            render(i, vehicle=self.path.startswith("/example/vehicle/")),
                            "image/png",
                        )
                    data = (ROOT / "examples" / key / f"{i}.png").read_bytes()
                    return self.reply(200, data, "image/png")
        self.reply(404, b"{}")

    def do_POST(self):
        if (
            not self.allowed()
            or self.path != "/run"
            or self.headers.get("Origin") != "http://" + self.headers["Host"]
            or self.headers.get_content_type() != "application/json"
        ):
            return self.reply(403, b"{}")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 81_000_000:
                return self.reply(
                    413, json.dumps(dict(error="写真は合計60 MB以下にしてください。")).encode()
                )
            result = run_request(json.loads(self.rfile.read(size)))
        except (ValueError, KeyError, TypeError, OverflowError) as e:
            message = (
                str(e)
                if isinstance(e, ValueError) and any(ord(c) > 255 for c in str(e))
                else "入力の写真と寸法を確認してください。"
            )
            return self.reply(400, json.dumps(dict(error=message)).encode())
        except Exception:
            traceback.print_exc()
            return self.reply(
                400,
                json.dumps(
                    dict(error="復元に失敗しました。対象の向きと背景を確認してください。")
                ).encode(),
            )
        self.reply(200, json.dumps(result, separators=(",", ":")).encode())


def serve(port=8787, initial="lens"):
    with HTTPServer(("127.0.0.1", port), Handler) as server:
        server.initial = initial
        print(f"Fourview3D   http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
