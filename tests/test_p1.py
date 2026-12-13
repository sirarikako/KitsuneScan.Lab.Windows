"""P1 deterministic fixtures from Android reference semantics, plus cache tests."""
from dataclasses import asdict
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lab.pipeline_config import CompositionConfig
from lab.postprocess import compose
from lab.recompose import preview_cached, export_cached, cached_inputs


@pytest.mark.parametrize("mode,expected", [
    ("full", [130, 130, 130, 130, 130]),
    ("masked", [0, 130, 130, 130, 130]),
    ("hard_erase", [0, 255, 255, 255, 255]),
    ("hybrid", [0, 130, 130, 255, 255]),
])
def test_threshold_boundaries(mode, expected):
    base = np.zeros((1, 5, 3), np.uint8)
    raw = np.full_like(base, 130)
    score = np.array([[.399, .4, .799, .8, 1]], np.float32)
    evaluated = compose(base, raw, score, CompositionConfig(.4, mode), diagnostics=True)
    assert evaluated.image[0, :, 0].tolist() == expected
    assert evaluated.diagnostics["ai_threshold_mask"][0].tolist() == [0, 255, 255, 255, 255]


@pytest.mark.parametrize("target,expected", [
    ("replacement_only", [130, 130, 130, 255, 130, 0, 0]),
    ("hard_erase_only", [0, 130, 255, 255, 255, 0, 0]),
    ("both", [130, 130, 255, 255, 255, 0, 0]),
])
def test_android_independent_targets_and_priority(target, expected):
    base = np.zeros((1, 7, 3), np.uint8)
    raw = np.full_like(base, 130)
    score = np.array([[0, .5, 0, .9, 0, 0, 0]], np.float32)
    evaluated = compose(base, raw, score, CompositionConfig(.5, "hybrid", .8, "morphological", 1, target), diagnostics=True)
    assert evaluated.image[0, :, 0].tolist() == expected
    masks = evaluated.diagnostics
    assert not np.any(masks["ai_replacement_mask"] & masks["ai_hard_erase_mask"])


def test_full_ignores_expansion_and_ink_conserves():
    base = np.repeat(np.array([[0, 0, 0, 255, 255]], np.uint8)[..., None], 3, axis=2)
    raw = np.repeat(np.array([[255, 191, 192, 0, 255]], np.uint8)[..., None], 3, axis=2)
    score = np.array([[.6, .6, .6, .6, .3]], np.float32)
    p = CompositionConfig(.5, "full", .8, "morphological", 8)
    result = compose(base, raw, score, p, diagnostics=True)
    assert "ai_expanded_mask" not in result.diagnostics
    assert np.array_equal(result.image, raw)
    s = result.statistics
    assert (s["original_ink_pixels"], s["actual_erased_ink_pixels"], s["added_ink_pixels"], s["remaining_ink_pixels"]) == (3, 2, 1, 2)
    assert s["original_ink_pixels"] - s["actual_erased_ink_pixels"] + s["added_ink_pixels"] == s["remaining_ink_pixels"]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -.01, 1.01])
def test_invalid_score(bad):
    rgb = np.zeros((1, 1, 3), np.uint8)
    with pytest.raises(ValueError):
        compose(rgb, rgb, np.array([[bad]], np.float32))


def make_page(root, method="adaptive", with_input=True):
    page = root / "old" / "page-001"
    page.mkdir(parents=True)
    base = np.zeros((8, 8, 3), np.uint8)
    raw = np.full_like(base, 130)
    model = np.full_like(base, 200)
    score = np.zeros((8, 8), np.float32)
    score[2, 1] = .9
    for name, rgb in (("original", base), ("ai_raw", raw)):
        Image.fromarray(rgb).save(page / f"{name}.png")
    if with_input:
        Image.fromarray(model).save(page / "model_input.png")
    np.save(page / "score.npy", score)
    (page / "metadata.json").write_text(json.dumps({"parameters": {
        "mask_semantics": "handwriting_mean_direct_v2", "preprocessing": method, "threshold": .5, "mode": "masked"}}))
    return page


def test_model_input_base_and_full_grid_preview_export(tmp_path):
    page = make_page(tmp_path)
    p = CompositionConfig(.5, "hybrid", .8, "morphological", 1, "replacement_only", "model_input")
    before = {f.name: f.read_bytes() for f in page.iterdir()}
    preview, _ = preview_cached(page, .5, "hybrid", x=50, y=50, zoom=2, policy=p)
    archive = export_cached(page, tmp_path / "out", .5, "hybrid", policy=p)
    with zipfile.ZipFile(archive) as z:
        import io
        with Image.open(io.BytesIO(z.read("page-001/result.png"))) as img:
            assert np.array_equal(np.array(preview), np.array(img)[2:6, 2:6])
            assert np.array(img)[2, 2, 0] == 130  # seed outside viewport
            assert np.array(img)[7, 7, 0] == 200
        row = json.loads(z.read("summary.json"))[0]
        assert row["parameters"]["composition"] == asdict(p)
        assert "page-001/ai_expanded_mask.png" in z.namelist()
        assert row["performance"]["quality_composition"]["ink_reference"] == "model_input"
    assert before == {f.name: f.read_bytes() for f in page.iterdir()}


def test_missing_model_input_allows_legacy_only(tmp_path):
    page = make_page(tmp_path, with_input=False)
    preview_cached(page, .5, "masked")
    with pytest.raises(ValueError, match="model input"):
        preview_cached(page, .5, "masked", policy=CompositionConfig(.5, "masked", base="model_input"))
    with pytest.raises(ValueError, match="model input"):
        export_cached(page, tmp_path / "out", .5, "masked",
                      policy=CompositionConfig(.5, "masked", base="model_input"))


def test_no_transform_alias_requires_recorded_method(tmp_path):
    page = make_page(tmp_path, method="none", with_input=False)
    preview_cached(page, .5, "masked", policy=CompositionConfig(.5, "masked", base="model_input"))


def test_reexport_removes_inapplicable_diagnostics(tmp_path):
    page = make_page(tmp_path)
    p = CompositionConfig(.5, "hybrid", .8, "morphological", 1, "both")
    archive = export_cached(page, tmp_path / "out", .5, "hybrid", policy=p)
    extracted = tmp_path / "extracted"
    with zipfile.ZipFile(archive) as z:
        z.extractall(extracted)
    second = export_cached(extracted / "page-001", tmp_path / "out", .5, "full")
    with zipfile.ZipFile(second) as z:
        assert "page-001/ai_expanded_mask.png" not in z.namelist()
        assert "page-001/ai_replacement_mask.png" not in z.namelist()
        assert "page-001/ai_hard_erase_mask.png" not in z.namelist()
