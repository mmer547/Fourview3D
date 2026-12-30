"""Local integration tests using only bundled synthetic photos and a headless browser."""

import io
import json
import os
import threading
import zipfile
from importlib.util import find_spec
from pathlib import Path

import trimesh

from fourview.mesh import verify
from fourview.web import ROOT, Handler, HTTPServer


def test(page, output):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.click("#go")
    assert "指定" in page.inner_text("#notice")
    for kind, want in [("lens", 4), ("objects", 4), ("board", 5), ("figure", 4)]:
        page.click("[data-k=" + kind + "]")
        assert not page.is_visible("#save") and not page.locator("#photos img").count()
        page.click("#sample")
        page.wait_for_selector("#photos img")
        assert page.is_visible("#mixed") == (kind != "figure")
        assert page.is_visible("#lines") == (kind != "figure")
        if kind != "figure":
            assert page.is_checked("#mixed") and page.is_checked("#lines")
            if kind == "objects":
                page.uncheck("#lines")
        if kind == "lens":
            page.locator("#selector button").first.click()
            page.click("#go")
            page.wait_for_selector("#save", timeout=60000)
            assert "右後方" in page.inner_text("#notice")
            page.locator("#selector button").nth(1).click()
            assert not page.is_visible("#save")
        if kind == "board":
            assert not page.is_visible("#length")
            assert page.is_visible("#flip")
            assert page.is_checked("#edges")
            page.uncheck("#edges")
            assert not page.is_visible("#hollow")
            page.check("#edges")
            assert page.request.get(page.url + "board.pdf").body().startswith(b"%PDF")
        if kind == "objects":
            page.select_option("#shape", "vessel")
            assert page.is_visible("#wall") and not page.is_visible("#lines")
            page.select_option("#shape", "auto")
            assert not page.is_visible("#wall")
        if kind == "figure":
            page.fill("#height", "105")
        assert page.input_value("#step") == "off"
        cad = kind == "board" and find_spec("OCP") and find_spec("igl")
        page.select_option("#step", "cad" if cad else "full" if kind == "board" else "light")
        assert page.is_visible("#stepHint")
        page.click("#go")
        page.wait_for_selector("#save", timeout=60000)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert page.evaluate("depth.filter(d=>d>-1e7).length") > 3500
        page.screenshot(path=output / (kind + ".png"), full_page=True)
        page.click("#side")
        page.click("#top")
        with page.expect_download(timeout=30000) as step_download:
            page.click("#saveStep")
        step_bytes = step_download.value.path().read_bytes()
        assert step_bytes.startswith(b"ISO-10303-21;")
        if cad:
            assert b"ADVANCED_FACE(" in step_bytes
        else:
            assert b"FACETED_BREP(" in step_bytes
        with page.expect_download(timeout=30000) as download:
            page.click("#save")
        with zipfile.ZipFile(download.value.path()) as z:
            assert z.testzip() is None
            human = kind == "figure"
            report = json.loads(z.read("report.json" if human else "decision.json"))
            assert report.get("used", report.get("views")) == want
            step_name = "figure.step" if human else "model.step"
            assert report["step"]["file"] == step_name
            assert z.read(step_name) == step_bytes
            if cad:
                assert report["step"]["checked"]
                assert (
                    json.loads(z.read("model.fvparam.json"))["values"]
                    == report["step"]["parameters"]
                )
                assert "model.scale" in z.read("parameters.csv").decode()
                assert "設計要素" in page.inner_text("#metrics")
                assert ("cad-features.csv" in z.namelist()) == bool(report["step"]["features"])
            assert ("mixed" in report) == (not human)
            assert ("features" in report) == (kind in ("board", "lens"))
            mesh = trimesh.load(
                io.BytesIO(z.read("figure.stl" if human else "model.stl")), file_type="stl"
            )
            verify(mesh)
            if human:
                assert abs(mesh.extents[2] - 105) < 0.001 and "figure.glb" in z.namelist()
            elif kind == "board":
                assert abs(mesh.extents[2] - 42) < 0.8 and "board" in report
                assert "検出マーカー数" in page.inner_text("#metrics")
                assert "段付き形状" in page.inner_text("#metrics")
                assert "edges/0.jpg" in z.namelist()
            else:
                assert abs(max(mesh.extents) - (75 if kind == "lens" else 80)) < 0.001
            print(kind, report["status"], mesh.extents, flush=True)
        page.set_viewport_size({"width": 390, "height": 845})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.screenshot(path=output / (kind + "-mobile.png"), full_page=True)
        page.set_viewport_size({"width": 1160, "height": 900})
        if kind == "board":
            page.check("#flip")
        else:
            page.fill("#height" if kind == "figure" else "#length", "123")
        assert not page.is_visible("#save")
        assert not page.is_visible("#saveStep")
    page.click("#clear")
    for i in range(3):
        page.locator("input[type=file]").nth(i).set_input_files(
            ROOT / "examples" / "figure" / f"{i}.png"
        )
    page.click("#go")
    page.wait_for_selector("#save", timeout=60000)
    assert "120" in page.inner_text("#metrics")
    assert not page.is_visible("#saveStep")
    page.click("[data-k=board]")
    page.select_option("#boardModel", "vehicle")
    assert not page.is_visible("#featureBox") and page.is_visible("#vehicleHint")
    page.click("#sample")
    page.wait_for_selector("#photos img")
    assert page.input_value("#boardModel") == "vehicle" and not page.is_visible("#flip")
    page.check("#holdout")
    page.click("#go")
    page.wait_for_selector("#save", timeout=120000)
    assert "復元には未使用" in page.inner_text("#metrics")
    assert "推定軸間距離" in page.inner_text("#metrics")
    page.screenshot(path=output / "board-vehicle.png", full_page=True)
    page.click("#review")
    assert page.locator("#inspectView").input_value() == "4"
    page.wait_for_function("document.querySelector('#inspectImage').naturalWidth > 0")
    page.click("#actual")
    assert page.inner_text("#actual") == "全体表示"
    page.select_option("#inspectView", "0")
    assert page.inner_text("#actual") == "原寸表示"
    page.click("#dismiss")
    page.select_option("#boardModel", "regular")
    assert not page.is_visible("#review")
    assert not page.is_visible("#save") and page.is_visible("#edges")
    assert not errors, errors


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    with HTTPServer(("127.0.0.1", 0), Handler) as srv, sync_playwright() as p:
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        browser = p.chromium.launch(
            executable_path=os.getenv("CHROMIUM", "/usr/bin/chromium"), args=["--no-sandbox"]
        )
        page = browser.new_page(viewport={"width": 1160, "height": 900})
        try:
            page.goto(f"http://127.0.0.1:{srv.server_port}/")
            output = Path(os.getenv("SCREEN_DIR", "screens"))
            output.mkdir(parents=True, exist_ok=True)
            test(page, output)
        finally:
            browser.close()
            srv.shutdown()
