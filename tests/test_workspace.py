import app


def test_batch_defaults_do_not_change_page_policies():
    state = {"pages": ["page-001"], "policies": {"page-001": (0.5, "full")}}
    changed = app.workspace_adjust(state, app.BATCH_SCOPE, 0.5, "full",
                                   "masked", 0.4, "model_input", 50, 50, 1, "mask")
    assert changed[:3] == (state, 0.4, "masked")
    assert state["policies"]["page-001"] == (0.5, "full")


def test_current_page_policy_is_independent(monkeypatch):
    state = {"pages": ["page-001", "page-002"],
             "policies": {"page-001": (0.5, "full"), "page-002": (0.5, "full")}}
    monkeypatch.setattr(app, "workspace_render", lambda *args: (None,) * 6)
    changed = app.workspace_adjust(state, "page-001", 0.5, "full",
                                   "masked", 0.4, "model_input", 50, 50, 1, "mask")
    new_state = changed[0]
    assert new_state["policies"] == {"page-001": (0.4, "masked"), "page-002": (0.5, "full")}
    assert state["policies"]["page-001"] == (0.5, "full")
    assert changed[1:3] == (0.5, "full")
    recalled = app.workspace_select(new_state, "page-001", 0.5, "full",
                                   "model_input", 50, 50, 1, "mask")
    assert recalled[0]["value"] == "masked"
    assert recalled[1]["value"] == 0.4
    saved = []
    monkeypatch.setattr(app, "save_variant", lambda *args: saved.append(args))
    app.workspace_save(new_state, "page-001")
    assert saved == [(new_state, "page-001", 0.4, "masked")]


def test_slider_never_stretches_different_grids():
    from PIL import Image
    left = Image.new("L", (20, 30), 20)
    right = Image.new("RGB", (20, 30), (0, 0, 0))
    pair, notice = app.comparison_pair(left, right)
    assert not notice
    assert [im.mode for im in pair] == ["RGB", "RGB"]
    assert [im.size for im in pair] == [(20, 30), (20, 30)]
    pair, notice = app.comparison_pair(left, Image.new("RGB", (30, 20)))
    assert pair is None and notice
    assert app.comparison_pair(None, right) == (None, "")


def test_workspace_has_native_comparison_and_sidebar():
    import gradio as gr
    demo = app.build_app()
    assert any(isinstance(block, gr.Sidebar) for block in demo.blocks.values())
    assert any(isinstance(block, gr.ImageSlider) for block in demo.blocks.values())


def test_single_and_experiment_methods_use_same_ordered_pipeline():
    assert app.effective_methods("adaptive") == ["adaptive"]
    assert app.effective_methods(["sauvola", "adaptive", "adaptive"]) == ["adaptive", "sauvola"]
    assert app.effective_methods([]) == ["none"]
    settings = app.visible_settings("strnet2", False, "cpu", "none", ["adaptive", "sauvola"])
    assert all(settings[i]["visible"] for i in (5, 6, 7))
    settings = app.visible_settings("opencv", False, "cpu", "adaptive", ["sauvola"])
    assert not any(settings[i]["visible"] for i in (5, 6, 7))


def test_experiment_cannot_dispatch_cloud_or_opencv(monkeypatch):
    import gradio as gr
    import pytest
    called = []
    monkeypatch.setattr(app, "process", lambda *args, **kwargs: called.append(args))
    # Signature mirrors process; no network or model is launched.
    import inspect
    args = [None] * (len(inspect.signature(app.process_experiment).parameters) - 1)
    args[1] = "baidu-v2"
    with pytest.raises(gr.Error):
        app.process_experiment(*args)
    assert called == []
    args[1] = "strnet2"
    app.process_experiment(*args)
    assert len(called) == 1


def test_scoped_callbacks_reject_stale_page_and_batch(monkeypatch):
    state = {"folder": "/runs/new", "pages": ["page-001", "page-002"],
             "policies": {"page-001": (0.5, "full"), "page-002": (0.3, "masked")}}
    old = {**state, "folder": "/runs/old"}
    monkeypatch.setattr(app, "workspace_render", lambda *args: (None,) * 6)
    key = app.page_key(state, "page-002")
    stale = app.scope_key(state, "page-001")
    args = ("model_input", 50, 50, 1, "mask")
    assert all(v == {"__type__": "update"} for v in app.adjust_mode(state, key, stale, 0.5, "full", "full", *args))
    assert app.decode_page(state, app.page_key(old, "page-002")) is None
    assert not app.scope_matches(state, key, app.scope_key(old, "page-002"))
    fresh = app.scope_key(state, "page-002")
    updated = app.adjust_mode(state, key, fresh, 0.5, "full", "full", *args)[0]
    assert updated["policies"]["page-002"] == (0.3, "full")
    updated = app.adjust_threshold(updated, key, fresh, 0.5, "full", 0.4, *args)[0]
    assert updated["policies"]["page-002"] == (0.4, "full")
    assert updated["policies"]["page-001"] == (0.5, "full")


def test_render_decodes_only_displayed_images(monkeypatch, tmp_path):
    from PIL import Image
    state = {"folder": str(tmp_path), "pages": ["page-001"],
             "policies": {"page-001": (0.5, "full")}}
    reads = []
    def read(path, name, *args):
        reads.append(name)
        return Image.new("RGB", (10, 10))
    monkeypatch.setattr(app, "preview_image", read)
    monkeypatch.setattr(app, "preview_cached", lambda *args: (Image.new("RGB", (10, 10)), Image.new("L", (10, 10))))
    app.workspace_render(state, "page-001", "model_input", 50, 50, 1, "model_input")
    assert reads == ["model_input"]
    reads.clear()
    app.workspace_render(state, "page-001", "model_input", 50, 50, 1, "mask")
    assert reads == ["model_input", "mask"]


def test_experiment_preview_preserves_repair_failure(monkeypatch):
    monkeypatch.setattr(app, "preview_stages", lambda *args: (None, None, [], "覆盖超过40%"))
    assert app.preview_experiment() == ([], "覆盖超过40%")


def test_batch_commit_is_single_workspace_render(monkeypatch):
    calls = []
    monkeypatch.setattr(app, "workspace_render", lambda *args: calls.append(args) or (None,) * 6)
    state = {"folder": "/runs/new", "pages": ["page-001"], "policies": {"page-001": (0.5, "full")}}
    result = app.commit_batch(state, "archive.zip", [], "done", 0.5, "full", "model_input", 50, 50, 1, "mask")
    assert len(calls) == 1
    assert result[0] is state
    assert result[-1] == app.scope_key(state, "page-001")
