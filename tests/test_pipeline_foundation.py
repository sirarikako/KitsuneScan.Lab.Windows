"""W0 synthetic regression. No external models or personal document data."""
from dataclasses import replace, asdict
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
from PIL import Image

from lab import ai_engine
from lab.ai_engine import StraidrEngine
from lab.artifact_contract import GridSize, artifact_metadata, REGISTRY, MASK_IMAGES
from lab.engines import ColorEngine
from lab.experiment import run_batch
from lab.pipeline_config import (CompositionConfig, InputConfig, ModelInputConfig,
                                 InferenceConfig, ColorPreeraseConfig, PipelineConfig)
from lab.preprocess import METHODS, preprocess, resize_for_processing
from lab.recompose import cached_inputs, preview_cached, export_cached, apply_policy


def test_config_roundtrip_and_inference_identity():
    config = PipelineConfig(InputConfig(1200), ModelInputConfig("adaptive", 101, 10, .2),
                            InferenceConfig("strnet2", "gpu", 0, 512, "upstream", "blend"),
                            CompositionConfig(.5, "full"), ColorPreeraseConfig(("red",)))
    value = json.loads(json.dumps(config.to_dict()))
    assert PipelineConfig.from_dict(value) == config
    assert config.inference.halo == 106
    changed = replace(config, composition=CompositionConfig(.8, "masked"))
    assert changed.inference_identity() == config.inference_identity()
    assert replace(config, model_input=ModelInputConfig()).inference_identity() != config.inference_identity()
    assert replace(config, color_preerase=None).inference_identity() != config.inference_identity()
    value.pop("color_preerase")
    assert PipelineConfig.from_dict(value).color_preerase is None
    value["inference"]["halo"] = 64
    with pytest.raises(ValueError):
        PipelineConfig.from_dict(value)


@pytest.mark.parametrize("create", [
    lambda: CompositionConfig(float("nan")),
    lambda: CompositionConfig(.9, "hybrid", .8),
    lambda: InputConfig(2000),
    lambda: ModelInputConfig("adaptive", 100),
    lambda: InferenceConfig(tile=128),
    lambda: ColorPreeraseConfig(("green",)),
])
def test_invalid_config(create):
    with pytest.raises(ValueError):
        create()


@pytest.mark.parametrize("source,base", [
    ((121, 103), (121, 103)), ((4001, 3001), (1600, 1200)),
    ((1, 4001), (1, 1600)),
])
def test_grid_mapping(source, base):
    a, b = GridSize(*source), GridSize(*base)
    assert b.mapping_from(a) == {"scale_x": base[0] / source[0],
                                "scale_y": base[1] / source[1], "pixel_center": "half_pixel"}


def test_cloud_contract_never_claims_local_inference_or_output_mapping(tmp_path):
    Image.new("RGB", (7, 5)).save(tmp_path / "api_input.png")
    Image.new("RGB", (4, 3)).save(tmp_path / "result.png")
    contract = artifact_metadata(tmp_path, GridSize(23, 17), GridSize(23, 17), GridSize(4, 3), cloud=True)
    assert contract["grids"]["CLOUD_INPUT"] == {"width": 7, "height": 5}
    assert contract["grids"]["CLOUD_OUTPUT"] == {"width": 4, "height": 3}
    assert contract["output_grid"] == "CLOUD_OUTPUT"
    assert "INFERENCE" not in contract["grids"]
    assert list(contract["mappings"]) == ["SOURCE_to_BASE"]
    assert "composition_base" not in contract
    assert not any(a["available"] and a["is_mask"] for a in contract["artifacts"])
    assert not REGISTRY["score"].is_mask and "score" in MASK_IMAGES


@pytest.fixture
def legacy_page(tmp_path):
    page = tmp_path / "old" / "page-001"
    page.mkdir(parents=True)
    base = np.full((7, 11, 3), 110, np.uint8)
    raw = np.full_like(base, 255)
    score = np.zeros(base.shape[:2], np.float32)
    score[0, 0] = .8
    Image.fromarray(base).save(page / "original.png")
    Image.fromarray(raw).save(page / "ai_raw.png")
    np.save(page / "score.npy", score)
    (page / "metadata.json").write_text(json.dumps({"parameters": {
        "mask_semantics": "handwriting_mean_direct_v2", "threshold": .5, "mode": "masked"}}))
    return page


@pytest.mark.parametrize("fault", ["nan", "inf", "dtype", "shape", "missing", "direction", "color_dimensions"])
def test_preview_and_export_reject_same_corrupt_legacy_artifacts(legacy_page, tmp_path, fault):
    page = legacy_page
    # Validate once so a changed file must invalidate the successful check.
    _, score = cached_inputs(page)
    assert not score.flags.writeable
    score = np.array(score)
    if fault in ("nan", "inf"):
        score[0, 0] = np.nan if fault == "nan" else np.inf
    elif fault == "dtype":
        score = score.astype(np.float64)
    elif fault == "shape":
        score = score[:, :-1]
    elif fault == "missing":
        (page / "ai_raw.png").unlink()
    elif fault == "direction":
        (page / "metadata.json").write_text(json.dumps({"parameters": {"mask_semantics": "inverse"}}))
    elif fault == "color_dimensions":
        (page / "metadata.json").write_text(json.dumps({"parameters": {
            "mask_semantics": "handwriting_mean_direct_v2", "color_preerase": {"method": "combined"}}}))
        Image.new("RGB", (11, 7)).save(page / "color_result.png")
        Image.new("L", (2, 3)).save(page / "color_mask.png")
    if fault in ("nan", "inf", "dtype", "shape"):
        replacement = page / "replacement.npy"
        np.save(replacement, score)
        replacement.replace(page / "score.npy")
    with pytest.raises((ValueError, OSError)):
        preview_cached(page, .5, "masked", zoom=2)
    with pytest.raises((ValueError, OSError)):
        export_cached(page, tmp_path / "results", .5, "masked")


@pytest.mark.parametrize("mode", ["full", "masked"])
@pytest.mark.parametrize("with_color", [False, True])
def test_batch_config_cache_and_legacy_pixel_semantics(tmp_path, monkeypatch, mode, with_color):
    image = np.full((23, 31, 3), 180, np.uint8)
    image[3:5, 4:20] = (230, 30, 30)
    image[10:12, 5:18] = (20, 20, 20)
    source = tmp_path / "input.png"
    Image.fromarray(image).save(source)
    before = source.read_bytes()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"weight_sha256": "f" * 64}))
    monkeypatch.setattr(ai_engine, "MANIFEST", manifest)
    monkeypatch.setattr(ai_engine, "gpu_validated", lambda: False)
    monkeypatch.setattr(StraidrEngine, "python", lambda self: Path("unused"))
    calls = []

    def fake_worker(command, *args, **kwargs):
        calls.append(command)
        def path(flag):
            return Path(command[command.index(flag) + 1])
        with Image.open(path("--input")) as img:
            base = np.array(img)
        model = base
        if "--model-input" in command:
            with Image.open(path("--model-input")) as img:
                model = np.array(img)
        raw = 255 - model
        score = np.zeros(base.shape[:2], np.float32)
        score[10:12, 6:15] = .8
        result, mask = apply_policy(base, raw, score, .5, mode)
        for flag, arr in (("--output", result), ("--mask", mask), ("--raw-output", raw)):
            Image.fromarray(arr).save(path(flag))
        np.save(path("--score-output"), score)
        path("--metrics").write_text("{}")

    monkeypatch.setattr(ai_engine, "run_worker", fake_worker)
    color = ColorEngine(colors=("red",)) if with_color else None
    engine = StraidrEngine(mode=mode, device="auto", color=color)
    engines = [engine.with_preprocessing(method) for method in METHODS]
    folder, rows, archive = run_batch([source] * len(engines), engines[0], tmp_path / "runs",
                                      comparison_engines=engines)
    assert len(calls) == len(METHODS)
    assert source.read_bytes() == before
    assert all(row["status"] == "ok" for row in rows), rows
    base = color.run(image).image if color else image
    color_mask = color.run(image).mask if color else np.zeros(image.shape[:2], np.uint8)
    for row, method in zip(rows, METHODS):
        page = folder / row["page"]
        def read(name):
            with Image.open(page / (name + ".png")) as img:
                return np.array(img)
        expected_raw = 255 - preprocess(base, method)
        score = np.load(page / "score.npy")
        selected = score >= .5
        expected = expected_raw.copy() if mode == "full" else base.copy()
        if mode == "masked":
            expected[selected] = expected_raw[selected]
        expected_mask = np.maximum(selected.astype(np.uint8) * 255, color_mask)
        assert np.array_equal(read("ai_raw"), expected_raw)
        assert np.array_equal(read("result"), expected)
        assert np.array_equal(read("mask"), expected_mask)
        assert np.array_equal(read("changed"), np.any(image != expected, axis=2).astype(np.uint8) * 255)
        contract = row["artifact_contract"]
        base_name = "color_result.png" if color else "original.png"
        assert contract["composition_base"] == base_name
        assert contract["model_input"] == ("model_input.png" if method != "none" else base_name)
        assert row["requested_runtime"] == {"device": "auto", "threads": 0}
        assert row["pipeline_config"]["inference"]["device"] == "cpu"
        original = {p.name: p.read_bytes() for p in page.iterdir()}
        result, mask = preview_cached(page, .5, mode)
        assert np.array_equal(np.array(result), expected)
        assert np.array_equal(np.array(mask), expected_mask)
        variant = export_cached(page, tmp_path / "variants", .9, "masked")
        with zipfile.ZipFile(variant) as z:
            revised = json.loads(z.read("summary.json"))[0]
            assert revised["inference_snapshot"] == row["inference_snapshot"]
            assert revised["pipeline_config"]["composition"] == asdict(CompositionConfig(.9, "masked"))
            assert z.read("page-001/score.npy") == original["score.npy"]
        assert {p.name: p.read_bytes() for p in page.iterdir()} == original
    assert len(calls) == len(METHODS)
    assert archive.is_file()
