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


def test_workspace_has_native_comparison_and_sidebar(tmp_path):
    import gradio as gr
    demo = app.build_app(preferences_path=tmp_path / "prefs.json")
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
    import json
    page = tmp_path / "page-001"
    page.mkdir()
    (page / "metadata.json").write_text(json.dumps({"artifact_contract": {"grids": {"BASE": {"width":10,"height":10}, "INFERENCE": {"width":10,"height":10}}}}))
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


def test_preferences_roundtrip_and_only_whitelisted_keys(tmp_path):
    from lab.preferences import LabPreferences, DEFAULTS
    import json
    path = tmp_path / "results" / "lab_preferences.json"
    store = LabPreferences(path)
    assert store.load() == DEFAULTS
    changed = {
        "engine_name": "strnet2", "max_edge": 1600, "use_color": True,
        "colors": ["blue"], "color_method": "lab", "strength": 77, "dilation": 2,
        "methods": "adaptive", "experiment_methods": ["sauvola", "adaptive"],
        "window": 71, "offset": 17, "k": 0.35, "tile": 768, "preset": "upstream",
        "stitch": "crop", "device": "gpu", "threads": 6, "cloud_edges": True,
        "cloud_orient": True, "batch_mode": "masked", "batch_threshold": 0.4,
        "reference": "ai_raw", "comparison_mode": "wipe", "kind": "score",
    }
    store.update({**changed, "api_key": "SECRET_A", "secret_key": "SECRET_B",
                  "cloud_consent": True, "files": ["/private/photo.png"],
                  "folder": "/private/results", "policies": {"page-001": [0.2, "masked"]}})
    expected = {**DEFAULTS, **changed, "experiment_methods": ["adaptive", "sauvola"]}
    assert LabPreferences(path).load() == expected
    raw = path.read_text(encoding="utf-8")
    assert json.loads(raw) == expected
    assert set(json.loads(raw)) == set(DEFAULTS)
    assert "SECRET" not in raw and "/private/" not in raw
    store.update({"strength": 82})
    assert store.load() == {**expected, "strength": 82}


def test_preferences_corrupt_and_invalid_values(tmp_path):
    from lab.preferences import LabPreferences, DEFAULTS
    import json
    path = tmp_path / "prefs.json"
    store = LabPreferences(path)
    for broken in ("{broken", "null", "[]"):
        path.write_text(broken, encoding="utf-8")
        assert store.load() == DEFAULTS
    path.write_text(json.dumps({
        "engine_name": "bad", "tile": True, "window": 52, "strength": -1,
        "dilation": 3.5, "offset": 31, "k": 0.33, "batch_threshold": float("nan"),
        "colors": ["red", "unknown"], "experiment_methods": [],
        "use_color": "true", "cloud_edges": 1, "device": "gpu", "threads": 7,
        "reference": "../../private", "cloud_consent": True, "files": ["private.png"],
        "methods": "gray", "batch_mode": "masked",
    }), encoding="utf-8")
    assert store.load() == {**DEFAULTS, "device": "gpu", "methods": "gray", "batch_mode": "masked"}
    assert not list(tmp_path.glob(".lab-preferences-*"))


def test_preferences_atomic_failure_leaves_old_file(tmp_path, monkeypatch):
    from lab import preferences
    store = preferences.LabPreferences(tmp_path / "prefs.json")
    store.update({"strength": 75})
    before = store.path.read_bytes()
    def fail(*args):
        raise OSError("simulated replacement failure")
    monkeypatch.setattr(preferences.os, "replace", fail)
    assert "失败" in app.persist_preference(store, "strength", 90)
    assert store.path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [store.path]


def test_preferences_reset_preserves_history_and_current_policy(tmp_path, monkeypatch):
    import gradio as gr
    from lab.preferences import LabPreferences, DEFAULTS
    root = tmp_path / "results"
    store = LabPreferences(root / "lab_preferences.json")
    store.update({"batch_mode": "masked", "batch_threshold": 0.4, "reference": "ai_raw"})
    archive = root / "history.zip"
    archive.write_bytes(b"history")
    state = {"folder": str(root / "batch"), "pages": ["page-001"],
             "policies": {"page-001": (0.3, "masked")}}
    selection = app.page_key(state, "page-001")
    scope = app.scope_key(state, "page-001")
    calls = []
    monkeypatch.setattr(app, "workspace_render", lambda *args: calls.append(args) or (None,) * 6)
    reset = store.reset()
    outputs = app.preference_ui_values(reset, state, selection, scope, 50, 50, 1)
    n = len(app.PREFERENCE_CONTROLS)
    assert outputs[:n] == tuple(DEFAULTS[k] for k in app.PREFERENCE_CONTROLS)
    assert outputs[n:n+5] == (0.5, "full", gr.skip(), gr.skip(), False)
    assert calls[0][0] is state
    assert state["policies"]["page-001"] == (0.3, "masked")
    assert archive.read_bytes() == b"history"
    assert store.load() == DEFAULTS
    outputs = app.preference_ui_values(reset, state, app.BATCH_SCOPE,
                                       app.scope_key(state, app.BATCH_SCOPE), 50, 50, 1)
    assert outputs[n:n+5] == (0.5, "full", "full", 0.5, False)


def test_only_batch_policy_is_persisted(tmp_path, monkeypatch):
    from lab.preferences import LabPreferences
    store = LabPreferences(tmp_path / "prefs.json")
    state = {"folder": str(tmp_path / "batch"), "pages": ["page-001"],
             "policies": {"page-001": (0.5, "full")}}
    monkeypatch.setattr(app, "workspace_render", lambda *args: (None,) * 6)
    args = ("model_input", 50, 50, 1, "mask")
    selection = app.page_key(state, "page-001")
    out = app.adjust_with_preferences(store, "threshold", state, selection,
                                      app.scope_key(state, "page-001"), 0.5, "full", 0.4, *args)
    assert out[0]["policies"]["page-001"] == (0.4, "full")
    assert not store.path.exists()
    app.adjust_with_preferences(store, "mode", state, app.BATCH_SCOPE,
                                app.scope_key(state, app.BATCH_SCOPE), 0.5, "full", "masked", *args)
    app.adjust_with_preferences(store, "threshold", state, app.BATCH_SCOPE,
                                app.scope_key(state, app.BATCH_SCOPE), 0.5, "masked", 0.35, *args)
    assert store.load()["batch_mode"] == "masked"
    assert store.load()["batch_threshold"] == 0.35
    app.adjust_with_preferences(store, "threshold", state, app.BATCH_SCOPE,
                                app.scope_key(state, "page-001"), 0.35, "masked", 0.8, *args)
    assert store.load()["batch_threshold"] == 0.35


def test_build_loads_preferences_and_never_restores_cloud_consent(tmp_path, monkeypatch):
    import gradio as gr
    from lab.preferences import LabPreferences
    path = tmp_path / "prefs.json"
    LabPreferences(path).update({"engine_name": "baidu-v2", "device": "gpu",
                                 "batch_mode": "masked", "batch_threshold": 0.4,
                                 "comparison_mode": "wipe", "cloud_edges": True,
                                 "cloud_consent": True})
    demo = app.build_app(preferences_path=path)
    components = {getattr(block, "label", None): block for block in demo.blocks.values()
                  if getattr(block, "label", None)}
    assert components["处理引擎"].value == "baidu-v2"
    assert components["AI 输出模式"].value == "masked"
    assert components["查看方式"].value == "wipe"
    assert components["确认将所选图片上传百度，了解可能扣费"].value is False
    sliders = [b for b in demo.blocks.values() if isinstance(b, gr.Slider)]
    assert len(sliders) == 18
    assert all("lab-commit-slider" in b.elem_classes for b in sliders)
    monkeypatch.setattr(app, "gpu_validated", lambda *args: False)
    assert "不会自动降级" in app.environment_warning("strnet2", "gpu")
    assert app.environment_warning("baidu-v2", "gpu") == ""
    class Missing:
        def __init__(self, **kwargs): pass
        def python(self): raise RuntimeError("missing")
    monkeypatch.setattr(app, "StraidrEngine", Missing)
    assert "模型或运行环境不可用" in app.environment_warning("strnet2", "cpu")


def test_threshold_float_tail_is_canonicalized_before_update_and_persistence(tmp_path, monkeypatch):
    import json
    from lab.preferences import LabPreferences
    store = LabPreferences(tmp_path / "prefs.json")
    state = {"folder": str(tmp_path / "batch"), "pages": ["page-001"],
             "policies": {"page-001": (0.5, "full")}}
    monkeypatch.setattr(app, "workspace_render", lambda *args: (None,) * 6)
    args = ("model_input", 50, 50, 1, "mask")
    recalled = app.scope_key(state, app.BATCH_SCOPE)
    result = app.adjust_with_preferences(store, "threshold", state, app.BATCH_SCOPE,
                                         recalled, 0.5, "full", 0.30000000000000004, *args)
    assert result[1] == 0.3
    assert store.load()["batch_threshold"] == 0.3
    assert json.loads(store.path.read_text(encoding="utf-8"))["batch_threshold"] == 0.3
    result = app.adjust_with_preferences(store, "threshold", state, app.BATCH_SCOPE,
                                         recalled, 0.3, "full", 0.6000000000000001, *args)
    assert result[1] == 0.6
    assert store.load()["batch_threshold"] == 0.6

    selection = app.page_key(state, "page-001")
    result = app.adjust_with_preferences(store, "threshold", state, selection,
                                         app.scope_key(state, "page-001"), 0.6, "full",
                                         0.30000000000000004, *args)
    assert result[0]["policies"]["page-001"] == (0.3, "full")
    assert store.load()["batch_threshold"] == 0.6


def test_threshold_rejects_invalid_input_without_mutating_state_or_disk(tmp_path, monkeypatch):
    import gradio as gr
    from lab.preferences import LabPreferences
    store = LabPreferences(tmp_path / "prefs.json")
    store.update({"batch_threshold": 0.3})
    before = store.path.read_bytes()
    state = {"folder": str(tmp_path / "batch"), "pages": ["page-001"],
             "policies": {"page-001": (0.3, "full")}}
    def unexpected_render(*args):
        raise AssertionError("Invalid threshold must not trigger rendering")
    monkeypatch.setattr(app, "workspace_render", unexpected_render)
    args = ("model_input", 50, 50, 1, "mask")
    for value in (0.33, 0.300001, True, False, "0.3", None, 0.04, 0.96,
                  float("nan"), float("inf"), -float("inf")):
        for selection, recalled in ((app.BATCH_SCOPE, app.scope_key(state, app.BATCH_SCOPE)),
                                    (app.page_key(state, "page-001"), app.scope_key(state, "page-001"))):
            result = app.adjust_with_preferences(store, "threshold", state, selection,
                                                 recalled, 0.3, "full", value, *args)
            assert result == (gr.skip(),) * 12
            assert state["policies"]["page-001"] == (0.3, "full")
            assert store.path.read_bytes() == before


def test_p1_advanced_scope_and_persistence(tmp_path, monkeypatch):
    import gradio as gr
    from lab.preferences import LabPreferences, ADVANCED_DEFAULTS
    store = LabPreferences(tmp_path / "prefs.json")
    state = {"folder": str(tmp_path / "batch"), "pages": ["page-001", "page-002"],
             "policies": {"page-001": (.5, "hybrid"), "page-002": (.5, "masked")}}
    monkeypatch.setattr(app, "workspace_render", lambda *args: (None,) * 6)
    view = ("original", 50, 50, 1, "mask")
    selection = app.page_key(state, "page-001")
    fresh = app.scope_key(state, "page-001")
    form = (.9, "morphological", 2, "both", "model_input")
    output = app.apply_advanced(store, state, selection, fresh, .5, "full", ADVANCED_DEFAULTS, *form, *view)
    assert app.page_composition(output[0], "page-001").dilation_radius == 2
    assert app.page_composition(output[0], "page-002").dilation_radius == 0
    assert store.load()["batch_advanced"] == ADVANCED_DEFAULTS
    assert app.apply_advanced(store, state, selection, app.scope_key(state, "page-002"),
                              .5, "full", ADVANCED_DEFAULTS, *form, *view) == (gr.skip(),) * 9
    batch = app.apply_advanced(store, state, app.BATCH_SCOPE, app.scope_key(state, app.BATCH_SCOPE),
                               .5, "hybrid", ADVANCED_DEFAULTS, *form, *view)
    assert batch[0] == state
    assert store.load()["batch_advanced"] == batch[1]
    invalid = app.apply_advanced(store, state, selection, fresh, .5, "full", ADVANCED_DEFAULTS,
                                 .1, "morphological", 2, "both", "model_input", *view)
    assert invalid[:8] == (gr.skip(),) * 8
    assert store.load()["batch_advanced"] == batch[1]


def test_p2_advanced_current_page_and_next_batch(tmp_path, monkeypatch):
    from lab.preferences import LabPreferences, ADVANCED_DEFAULTS
    store = LabPreferences(tmp_path / "prefs.json")
    state = {"folder": str(tmp_path / "batch"), "pages": ["page-001"],
             "policies": {"page-001": (.5, "full")}}
    monkeypatch.setattr(app, "workspace_render", lambda *args: (None,) * 6)
    form = (.8, "none", 0, "replacement_only", "legacy")
    extra = {"residual_enabled": True, "residual_max_component_area": 123,
             "noise_enabled": True, "noise_max_area": 10}
    view = ("original", 50, 50, 1, "mask")
    selection = app.page_key(state, "page-001")
    result = app.apply_advanced(store, state, selection, app.scope_key(state,"page-001"),
                                .5,"full",ADVANCED_DEFAULTS,*form,*view,extra=extra)
    p = app.page_composition(result[0],"page-001")
    assert p.residual_enabled and p.noise_enabled and p.residual_max_component_area == 123
    assert store.load()["batch_advanced"] == ADVANCED_DEFAULTS
    result = app.apply_advanced(store,state,app.BATCH_SCOPE,app.scope_key(state,app.BATCH_SCOPE),
                                .5,"full",ADVANCED_DEFAULTS,*form,*view,extra=extra)
    assert result[0] == state
    assert store.load()["batch_advanced"]["noise_max_area"] == 10
