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
    runs.report(token, 1, 1, "exporting")
    assert runs.snapshot()["cancelable"]  # per-page saving is still cancellable
    runs.report(token, 1, 1, "archive")
    assert not runs.snapshot()["cancelable"]
    assert not runs.request_cancel()
    assert not cancel.is_set()
    runs.report(token, 1, 1, "complete")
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
    import zipfile
    import gradio as gr
    from gradio import processing_utils
    from gradio.state_holder import SessionState
    from PIL import Image
    from app import WorkspaceBlocks

    archive = tmp_path / "saved.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("summary.json", "[]")
    original = archive.read_bytes()
    runs = RunProgress()
    seen = []
    with WorkspaceBlocks(runs, analytics_enabled=False) as demo:
        token_input = gr.Textbox(visible=False)
        button = gr.Button("publish")
        output = gr.File()
        preview = gr.Image()

        def publish(token):
            seen.append(token)
            assert runs.snapshot()["active"]
            assert runs.snapshot()["fraction"] < 1
            return str(archive), Image.new("RGB", (8, 8), "white")

        demo.publish_callback = publish
        button.click(publish, token_input, [output, preview], concurrency_id="workspace")
    idx = next(i for i, fn in demo.fns.items() if fn.fn is publish)
    session = SessionState(demo)
    real_move = processing_utils.async_move_files_to_cache
    target_type = gr.File if failed_component == "file" else gr.Image

    async def fail_cache(value, block, *args, **kwargs):
        if isinstance(block, target_type):
            assert runs.snapshot()["fraction"] < 1
            assert not runs.request_cancel()
            raise OSError("simulated publication cache failure")
        return await real_move(value, block, *args, **kwargs)

    def ready():
        token = runs.reserve()
        runs.claim(token)
        runs.report(token, 1, 1, "archive")
        runs.mark_ready(token, [{"status": "ok"}])
        return token

    old = ready()
    with monkeypatch.context() as patch:
        patch.setattr(processing_utils, "async_move_files_to_cache", fail_cache)
        with pytest.raises(OSError, match="simulated publication cache failure"):
            asyncio.run(demo.process_api(idx, [old], state=session))
    s = runs.snapshot()
    assert s["status"] == "处理失败" and not s["active"] and s["fraction"] < 1
    assert archive.read_bytes() == original
    fresh = ready()
    with pytest.raises(gr.Error):
        asyncio.run(demo.process_api(idx, [old], state=session))
    assert runs.snapshot()["active"]
    assert seen == [old]
    asyncio.run(demo.process_api(idx, [fresh], state=session))
    assert seen == [old, fresh]
    assert runs.snapshot()["status"] == "处理完成"
    assert runs.snapshot()["fraction"] == 1
    with pytest.raises(gr.Error):
        asyncio.run(demo.process_api(idx, [fresh], state=session))
    assert runs.snapshot()["status"] == "处理完成"
