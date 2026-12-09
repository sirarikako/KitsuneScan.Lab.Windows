"""Real Chromium event/visibility regression; controlled batch fixture, not AI quality."""
import json
import os
import threading
from pathlib import Path
from uuid import uuid4

import pytest
from PIL import Image

pytestmark = pytest.mark.skipif(
    os.environ.get("KITSUNESCAN_BROWSER") != "1", reason="opt-in Chromium integration"
)


def test_workspace_progress_and_zoom_in_chromium(tmp_path, monkeypatch):
    from playwright.sync_api import sync_playwright, expect
    import app

    source = tmp_path / "sample.png"
    Image.new("RGB", (80, 100), "white").save(source)
    monkeypatch.setattr(app.StraidrEngine, "python", lambda self: None)
    monkeypatch.setattr(app, "ROOT", tmp_path / "results")
    gate = threading.Event()
    calls = []
    entered = threading.Event()

    def controlled_batch(paths, engine, root, progress, max_edge, cancel, comparison_engines):
        calls.append(len(paths))
        folder = root / uuid4().hex
        folder.mkdir(parents=True)
        rows = []
        for i, path in enumerate(paths, 1):
            progress(i, len(paths), "reading", 0, 0)
            progress(i, len(paths), "tiles", 0, 4)
            progress(i, len(paths), "tiles", 2, 4)
            entered.set()
            if not gate.wait(30):
                raise RuntimeError("browser test did not release batch fixture")
            if cancel.is_set():
                rows.extend({"page": f"page-{j:03d}", "source_name": p.name,
                             "status": "cancelled" if j == i else "skipped"}
                            for j, p in enumerate(paths[i-1:], i))
                progress(i, len(paths), "cancelled", 0, 0)
                break
            progress(i, len(paths), "tiles", 4, 4)
            page = folder / f"page-{i:03d}"
            page.mkdir()
            for name in ("original", "result"):
                Image.new("RGB", (80, 100), "white").save(page / f"{name}.png")
            (page / "metadata.json").write_text(json.dumps({"engine": "opencv"}))
            rows.append({"page": page.name, "source_name": path.name, "status": "ok"})
            progress(i, len(paths), "page_done", 0, 0)
        progress(len(paths), len(paths), "archive", 0, 0)
        import shutil
        archive = Path(shutil.make_archive(str(folder), "zip", root_dir=folder))
        progress(len(paths), len(paths), "cancelled" if cancel.is_set() else "complete", 0, 0)
        return folder, rows, archive

    monkeypatch.setattr(app, "run_batch", controlled_batch)
    prefs = tmp_path / "prefs.json"
    prefs.write_text(json.dumps({"experiment_methods": ["none", "gray"]}), encoding="utf-8")
    demo = app.build_app(preferences_path=prefs)
    _, url, _ = demo.launch(server_name="127.0.0.1", prevent_thread_lock=True,
                            inbrowser=False, quiet=True)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.goto(url, wait_until="domcontentloaded")
            progress = page.locator("#lab-run-progress")
            expect(progress).to_contain_text("未执行", timeout=20000)
            page.locator("input[type=file]").first.set_input_files(str(source))
            expect(page.get_by_text("sample.png", exact=False).first).to_be_visible(timeout=20000)
            page.locator("#lab-execute").click()
            expect(progress).to_contain_text("分块 2/4", timeout=20000)
            expect(page.locator("#lab-execute")).to_be_disabled()
            page.get_by_role("tab", name="实验测试").click()
            expect(progress).to_be_visible()
            expect(progress).to_contain_text("分块 2/4")
            expect(page.locator("#lab-experiment-execute")).to_be_disabled()
            page.locator("#lab-cancel").click()
            expect(progress).to_contain_text("正在取消")
            gate.set()
            expect(progress).to_contain_text("已取消", timeout=20000)
            expect(page.locator("#lab-experiment-execute")).to_be_enabled()

            gate.clear()
            entered.clear()
            page.locator("#lab-experiment-execute").click()
            expect(progress).to_contain_text("分块 2/4", timeout=20000)
            expect(progress).to_contain_text("sample.png")
            expect(progress).to_contain_text("任务 1/2")
            gate.set()
            expect(progress).to_contain_text("处理完成", timeout=20000)
            expect(progress).to_contain_text("100%")
            page.get_by_role("tab", name="结果比较").click()
            zoom = page.locator("#lab-view-zoom input[type=range]")
            expect(zoom).to_be_visible()
            zoom.focus()
            zoom.press("End")
            expect(zoom).to_have_value("8")
            page.get_by_text("滑杆比较", exact=True).click()
            expect(zoom).to_be_visible()
            page.locator("#lab-reset-zoom").click()
            expect(zoom).to_have_value("1")
            expect(page.locator("#lab-view-x input[type=range]")).to_have_value("50")
            expect(page.locator("#lab-view-y input[type=range]")).to_have_value("50")
            page.set_viewport_size({"width": 900, "height": 800})
            expect(zoom).to_be_visible()
            expect(page.locator("#lab-reset-zoom")).to_be_visible()
            assert calls == [1, 2]
            browser.close()
    finally:
        gate.set()
        demo.close()
