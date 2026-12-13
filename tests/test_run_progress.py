from lab.run_progress import RunProgress, progress_html
import pytest


def test_progress_lifecycle_and_real_tiles():
    now = [0]
    runs = RunProgress(lambda: now[0])
    token = runs.reserve()
    assert runs.snapshot()["status"] == "等待执行"
    with pytest.raises(ValueError):
        runs.reserve()
    runs.claim(token)
    runs.set_items(token, ["图片 1/2 · a · adaptive", "图片 1/2 · a · gray",
                           "图片 2/2 · b · adaptive", "图片 2/2 · b · gray"])
    runs.report(token, 1, 4, "tiles", 0, 8)
    now[0] = 12
    runs.report(token, 1, 4, "tiles", 3, 8)
    s = runs.snapshot()
    assert s["remaining"] == 20 and s["elapsed"] == 12
    assert s["fraction"] == pytest.approx(.95 * 3 / 8 / 4)
    assert "adaptive" in progress_html(s)
    runs.report(token, 1, 4, "page_done")
    runs.report(token, 2, 4, "loading")
    assert runs.snapshot()["fraction"] == .25
    assert runs.snapshot()["total"] == 0
    runs.report(token, 4, 4, "archive")
    runs.report(token, 4, 4, "complete")
    assert runs.snapshot()["fraction"] < 1
    runs.mark_ready(token, [{"status": "ok"}] * 4)
    assert runs.can_commit(token)
    runs.finish(token)  # success cannot precede a publication claim
    assert runs.snapshot()["fraction"] < 1
    assert runs.begin_publish(token)
    runs.finish(token)
    assert runs.snapshot()["fraction"] == 1
    assert runs.snapshot()["status"] == "处理完成"


@pytest.mark.parametrize("rows,status", [
    (["ok", "error"], "部分处理失败"),
    (["error"], "处理失败"),
    (["ok", "cancelled", "skipped"], "已取消"),
])
def test_terminal_states_and_stale_events(rows, status):
    runs = RunProgress()
    token = runs.reserve()
    runs.claim(token)
    if "cancelled" in rows:
        assert runs.request_cancel()
        runs.report(token, 2, 3, "cancelled")
        assert runs.snapshot()["status"] == "正在取消"
    runs.mark_ready(token, [{"status": v} for v in rows])
    assert runs.begin_publish(token)
    runs.finish(token)
    assert runs.snapshot()["status"] == status
    assert runs.snapshot()["fraction"] < 1
    fresh = runs.reserve()
    runs.claim(fresh)
    runs.report(token, 1, 1, "complete")
    runs.finish(token, failed=True)
    assert runs.snapshot()["status"] == "正在处理"
    runs.finish(fresh, failed=True)
    assert runs.snapshot()["status"] == "处理失败"


def test_waiting_expiration_and_cancellation():
    now = [0]
    runs = RunProgress(lambda: now[0])
    token = runs.reserve()
    runs.request_cancel()
    cancel = runs.claim(token)
    assert cancel.is_set()
    runs.finish(token, failed=True)
    old = runs.reserve()
    now[0] = 61
    fresh = runs.reserve()
    assert fresh != old
    with pytest.raises(ValueError):
        runs.claim(old)


def test_html_escapes_file_name():
    runs = RunProgress()
    token = runs.reserve()
    runs.claim(token)
    runs.set_items(token, ["<script>"])
    runs.report(token, 1, 1, "reading")
    assert "<script>" not in progress_html(runs.snapshot())


def test_reset_view_is_scoped(monkeypatch):
    import app
    state = {"folder": "/runs/current", "pages": ["page-001"]}
    selected = app.page_key(state, "page-001")
    called = []
    monkeypatch.setattr(app, "workspace_render", lambda *args: called.append(args) or (None,) * 6)
    result = app.reset_view(state, selected, app.scope_key(state, "page-001"), "original", "mask")
    assert result[:3] == (1, 50, 50)
    assert called[0][3:6] == (50, 50, 1)
    app.reset_view(state, selected, "stale", "original", "mask")
    assert len(called) == 1


def test_duplicate_claim_and_publish_do_not_change_live_run():
    runs = RunProgress()
    token = runs.reserve()
    runs.claim(token)
    with pytest.raises(ValueError):
        runs.claim(token)
    assert runs.snapshot()["status"] == "正在处理"
    runs.mark_ready(token, [{"status": "ok"}])
    assert runs.begin_publish(token)
    assert not runs.begin_publish(token)
    assert runs.snapshot()["active"]
    runs.finish(token)
    assert runs.snapshot()["status"] == "处理完成"


def test_abandoned_publish_expires_but_started_publish_does_not():
    now = [0]
    runs = RunProgress(lambda: now[0])
    token = runs.reserve()
    runs.claim(token)
    runs.mark_ready(token, [{"status": "ok"}])
    now[0] = 121
    assert not runs.can_commit(token)
    assert runs.snapshot()["status"] == "处理失败"
    fresh = runs.reserve()
    runs.claim(fresh)
    runs.mark_ready(fresh, [{"status": "ok"}])
    assert runs.begin_publish(fresh)
    now[0] = 500
    assert runs.snapshot()["active"]
    runs.finish(fresh)
    assert runs.snapshot()["status"] == "处理完成"


def test_cancel_rejected_during_archive_and_publication():
    runs = RunProgress()
    token = runs.reserve()
    cancel = runs.claim(token)
    runs.report(token, 1, 2, "exporting")
    assert runs.snapshot()["cancelable"]  # earlier-page saving is still cancellable
    runs.report(token, 2, 2, "exporting")
    assert not runs.snapshot()["cancelable"]
    assert not runs.request_cancel()
    runs.report(token, 2, 2, "archive")
    assert not runs.snapshot()["cancelable"]
    assert not runs.request_cancel()
    assert not cancel.is_set()
    runs.report(token, 2, 2, "complete")
    assert not runs.request_cancel()
    runs.mark_ready(token, [{"status": "ok"}])
    assert not runs.request_cancel()
    assert runs.begin_publish(token)
    assert not runs.request_cancel()
    assert not cancel.is_set()
    runs.finish(token)
    assert runs.snapshot()["status"] == "处理完成"


def test_accepted_processing_cancel_survives_archive_and_publication():
    runs = RunProgress()
    token = runs.reserve()
    cancel = runs.claim(token)
    assert runs.request_cancel()
    assert cancel.is_set()
    runs.report(token, 2, 3, "cancelled")
    runs.report(token, 3, 3, "archive")
    assert not runs.snapshot()["cancelable"]
    assert not runs.request_cancel()
    runs.mark_ready(token, [{"status": s} for s in ("ok", "cancelled", "skipped")])
    assert runs.begin_publish(token)
    assert not runs.request_cancel()
    runs.finish(token)
    s = runs.snapshot()
    assert s["status"] == "已取消" and s["success"] == 1 and s["stopped"] == 2
    assert s["fraction"] < 1


@pytest.mark.parametrize("failed_component", ["file", "image"])
def test_gradio_publication_postprocessing_failure_releases_run(tmp_path, monkeypatch, failed_component):
    import asyncio
    import copy
    import json
    import zipfile
    import gradio as gr
    from gradio import processing_utils
    from gradio.state_holder import SessionState
    from PIL import Image
    from app import build_app, page_key, scope_key, workspace_select_ui, render_scoped

    runs_demo = build_app(preferences_path=tmp_path / "preferences.json")
    runs = runs_demo.runs
    session = SessionState(runs_demo)
    publish = next(fn for fn in runs_demo.fns.values() if fn.fn is runs_demo.publish_callback)
    select = next(fn for fn in runs_demo.fns.values() if fn.fn is workspace_select_ui)
    render = next(fn for fn in runs_demo.fns.values() if fn.fn is render_scoped)
    published, page_dropdown, archive_output = publish.outputs[:3]
    recalled_scope = publish.outputs[-1]
    target_type = gr.File if failed_component == "file" else gr.Image
    real_move = processing_utils.async_move_files_to_cache
    view = ["original", 50, 50, 1, "mask"]

    def batch(name, color):
        folder = tmp_path / name
        folder.mkdir()
        pages = ["page_001", "page_002"]
        for index, page in enumerate(pages):
            path = folder / page
            path.mkdir()
            for filename in ["original.png", "result.png", "mask.png"]:
                Image.new("RGB", (16, 16), color if index == 0 else "blue").save(path / filename)
            (path / "metadata.json").write_text(json.dumps({"engine": "opencv"}), encoding="utf-8")
        archive = tmp_path / (name + ".zip")
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("summary.json", "[]")
        return {"folder": str(folder), "pages": pages, "policies": {}}, archive

    def ready(batch_state, archive):
        token = runs.reserve()
        runs.claim(token)
        runs.report(token, 1, 1, "archive")
        runs.mark_ready(token, [{"status": "ok"}])
        for block, value in zip(publish.inputs[1:5], [batch_state, str(archive), [], "done"]):
            session[block._id] = value
        return token

    def publish_batch(token):
        return asyncio.run(runs_demo.process_api(publish, [token, None, None, None, None, None, None, *view, None], state=session))

    a, archive_a = batch("A", "red")
    first = ready(a, archive_a)
    response_a = publish_batch(first)
    assert runs.snapshot()["fraction"] == 1
    assert session[published._id] == a
    first_key = page_key(a, a["pages"][0])
    assert response_a["data"][-1] == scope_key(a, a["pages"][0])
    assert session.config_values[page_dropdown._id]["props"]["value"] == first_key

    b, archive_b = batch("B", "green")
    original = archive_b.read_bytes()
    failed = ready(b, archive_b)
    output_ids = [block._id for block in publish.outputs]
    before = {key: copy.deepcopy(session.config_values[key]) for key in output_ids}
    old_ttl = session._state_ttl[published._id]
    old_dropdown = session[page_dropdown._id]
    injected = []

    async def fail_cache(value, block, *args, **kwargs):
        if isinstance(block, target_type) and kwargs.get("postprocess"):
            # The real publication handler has already written earlier outputs.
            assert session[published._id] == b
            assert runs.snapshot()["fraction"] < 1
            assert not runs.request_cancel()
            injected.append(block._id)
            raise OSError("simulated publication cache failure")
        return await real_move(value, block, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(processing_utils, "async_move_files_to_cache", fail_cache)
        with pytest.raises(OSError, match="simulated publication cache failure"):
            publish_batch(failed)
    assert injected
    snapshot = runs.snapshot()
    assert snapshot["status"] == "处理失败" and not snapshot["active"] and snapshot["fraction"] < 1
    assert archive_b.read_bytes() == original
    assert session[published._id] == a
    assert session._state_ttl[published._id] == old_ttl
    assert session[page_dropdown._id] is old_dropdown
    assert {key: session.config_values[key] for key in output_ids} == before
    assert session.config_values[recalled_scope._id]["props"]["value"] == scope_key(a, a["pages"][0])
    assert session.config_values[archive_output._id] == before[archive_output._id]

    # Use the actual queued event handlers and old browser page/scope, not
    # just a state dictionary assertion. Gradio must accept the old dropdown.
    selected = page_key(a, a["pages"][1])
    selected_result = asyncio.run(runs_demo.process_api(select, [None, selected, None, None, *view, None], state=session))
    recalled = selected_result["data"][-1]
    assert recalled == scope_key(a, a["pages"][1])
    zoom_result = asyncio.run(runs_demo.process_api(render, [None, selected, recalled, "original", 50, 50, 2, "mask"], state=session))
    from pathlib import Path
    with Image.open(Path(zoom_result["data"][0]["path"])) as image:
        assert image.size == (8, 8)
        assert image.getpixel((0, 0)) == (0, 0, 255)

    c, archive_c = batch("C", "yellow")
    fresh = ready(c, archive_c)
    with pytest.raises(gr.Error):
        publish_batch(failed)
    assert runs.snapshot()["active"] and session[published._id] == a
    response_c = publish_batch(fresh)
    assert session[published._id] == c
    assert response_c["data"][-1] == scope_key(c, c["pages"][0])
    assert session.config_values[page_dropdown._id]["props"]["value"] == page_key(c, c["pages"][0])
    assert runs.snapshot()["status"] == "处理完成"
    assert runs.snapshot()["fraction"] == 1
    with pytest.raises(gr.Error):
        publish_batch(fresh)
    assert session[published._id] == c
    assert runs.snapshot()["status"] == "处理完成"


@pytest.mark.parametrize("pages,phase,expected", [
    (1, "before_final_export", ["cancelled"]),
    (1, "during_final_write", ["ok"]),
    (3, "during_earlier_write", ["ok", "cancelled", "skipped"]),
    (3, "before_final_export", ["ok", "ok", "cancelled"]),
    (3, "during_final_write", ["ok", "ok", "ok"]),
])
def test_real_batch_final_write_cancellation_boundary(tmp_path, monkeypatch, pages, phase, expected):
    """Inject requests at exact boundaries; no sleeps or real thread timing."""
    import json
    import zipfile
    from pathlib import Path
    from PIL import Image
    from lab.engines import ColorEngine
    from lab.experiment import run_batch

    source = tmp_path / "input.png"
    Image.new("RGB", (16, 16), "white").save(source)
    runs = RunProgress()
    token = runs.reserve()
    cancel = runs.claim(token)
    observations = []
    events = []

    def request():
        before = runs.snapshot()
        accepted = runs.request_cancel()
        after = runs.snapshot()
        observations.append((before["cancelable"], accepted, after["status"], cancel.is_set()))

    def report(page, count, stage, done, total):
        events.append((page, stage))
        if phase == "before_final_export" and page == count and stage == "exporting":
            # Request wins the race before the gate is closed. It must be
            # honored by the actual final check, not disappear into a success.
            request()
        runs.report(token, page, count, stage, done, total)

    original_save = Image.Image.save
    def save(image, fp, *args, **kwargs):
        if isinstance(fp, Path) and fp.name == "original.png":
            page = int(fp.parent.name.split("-")[-1])
            if ((phase == "during_earlier_write" and page == 1)
                    or (phase == "during_final_write" and page == pages)):
                request()
        return original_save(image, fp, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", save)
    folder, rows, archive = run_batch([source] * pages, ColorEngine(), tmp_path / "results",
                                      progress=report, cancel=cancel)
    assert [row["status"] for row in rows] == expected
    assert len(observations) == 1
    if "cancelled" in expected:
        assert observations == [(True, True, "正在取消", True)]
    else:
        assert observations == [(False, False, "正在保存及打包", False)]
    assert not runs.snapshot()["cancelable"]
    assert not runs.request_cancel()
    assert runs.snapshot()["fraction"] < 1
    assert json.loads((folder / "summary.json").read_text(encoding="utf-8")) == rows
    with zipfile.ZipFile(archive) as z:
        assert json.loads(z.read("summary.json")) == rows
        for index, status in enumerate(expected, 1):
            name = f"page-{index:03d}/original.png"
            assert (name in z.namelist()) == (status == "ok")
    runs.mark_ready(token, rows)
    assert runs.begin_publish(token)
    assert not runs.request_cancel()
    runs.finish(token)
    s = runs.snapshot()
    assert s["success"] == expected.count("ok")
    if "cancelled" in expected:
        assert s["status"] == "已取消"
        assert s["fraction"] < 1
    else:
        assert s["status"] == "处理完成"
        assert s["fraction"] == 1
