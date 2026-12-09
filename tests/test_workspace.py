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
    monkeypatch.setattr(app, "workspace_render", lambda *args: (None,) * 4)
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
