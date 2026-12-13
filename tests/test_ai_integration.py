"""Real-weight integration checks, enabled explicitly by the AI CI job."""
import json
import os
import zipfile

import numpy as np
import pytest
from PIL import Image, ImageDraw

from lab.ai_engine import StraidrEngine
from lab.experiment import run_batch

pytestmark = pytest.mark.skipif(
    os.environ.get("KITSUNESCAN_REAL_AI") != "1",
    reason="Requires explicitly installed third-party model",
)


@pytest.mark.parametrize("tile,mode,size,preset,illumination", [
    (512, "masked", (389, 137), "fast", False),
    (256, "full", (137, 97), "upstream", True),
])
def test_real_ai_batch(tmp_path, tile, mode, size, preset, illumination):
    # Width crosses a tile stride, so the real model must process multiple tiles.
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.text((8, 8), "12 + 8 =", fill="black")
    draw.line([(65, 35), (75, 18), (88, 45), (100, 22)], fill="black", width=3)
    source = tmp_path / "中文_日本語.png"
    image.save(source)
    original_bytes = source.read_bytes()
    device = os.environ.get("KITSUNESCAN_REAL_AI_DEVICE", "cpu")
    threads = 1 if tile == 512 else 2
    engine = StraidrEngine(threshold=0.5, mode=mode, tile=tile, device=device, threads=threads, preset=preset, illumination=illumination)
    events = []
    folder, rows, archive = run_batch([source], engine, tmp_path / "results",
                                     progress=lambda *event: events.append(event))
    step = tile - 128
    total = ((size[0] + step - 1) // step) * ((size[1] + step - 1) // step)
    assert [e for e in events if e[2] == "tiles"] == [(1, 1, "tiles", i, total) for i in range(total + 1)]
    assert (1, 1, "loading", 0, 0) in events
    assert events[-1] == (1, 1, "complete", 0, 0)
    assert rows[0]["status"] == "ok", rows
    assert source.read_bytes() == original_bytes
    assert json.loads((folder / "summary.json").read_text(encoding="utf-8")) == rows
    assert rows[0]["parameters"]["tile"] == tile
    assert rows[0]["parameters"]["mode"] == mode
    assert rows[0]["parameters"]["mask_semantics"] == "handwriting_mean_direct_v2"
    assert rows[0]["parameters"]["preset"] == preset
    assert rows[0]["parameters"]["stitch"] == "blend"
    performance = rows[0]["performance"]
    assert performance["device"].startswith(device)
    assert performance["cpu_threads_requested"] == (threads if device == "cpu" else None)
    assert performance["tiles"] == total
    assert performance["model_forwards"] == total * (2 if preset == "upstream" else 1)
    assert 0 <= performance["score_min"] <= performance["score_max"] <= 1
    assert performance["model_load_seconds"] > 0
    assert performance["inference_seconds"] > 0
    page = folder / "page-001"
    arrays = {}
    for name in ("original", "result", "mask", "changed", "ai_raw", "score"):
        with Image.open(page / f"{name}.png") as output:
            assert output.size == size
            arrays[name] = np.array(output)
    score = np.load(page / "score.npy", allow_pickle=False)
    assert score.shape == arrays["mask"].shape and score.dtype == np.float32
    assert np.array_equal(arrays["mask"] > 0, score >= 0.5)
    assert np.array_equal(arrays["score"], np.rint(score * 255).astype(np.uint8))
    if mode == "full":
        assert np.array_equal(arrays["result"], arrays["ai_raw"])
    else:
        assert np.array_equal(arrays["result"][arrays["mask"] > 0], arrays["ai_raw"][arrays["mask"] > 0])
    assert (page / "model_input.png").exists() == illumination
    assert arrays["original"].shape == arrays["result"].shape
    assert set(np.unique(arrays["mask"])) <= {0, 255}
    assert np.array_equal(arrays["changed"] > 0, np.any(arrays["original"] != arrays["result"], axis=2))
    if mode == "masked":
        assert np.array_equal(arrays["original"][arrays["mask"] == 0], arrays["result"][arrays["mask"] == 0])
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert {"summary.json", "page-001/result.png", "page-001/mask.png", "page-001/metadata.json", "page-001/ai_raw.png", "page-001/score.png", "page-001/score.npy"} <= set(z.namelist())
    print(f"Real model tile={tile}, mode={mode}, seconds={rows[0]['seconds']}, performance={performance}")


def test_real_cpu_thread_comparison(tmp_path):
    if os.environ.get("KITSUNESCAN_REAL_AI_DEVICE", "cpu") != "cpu":
        pytest.skip("CPU thread comparison only")
    source = tmp_path / "same.png"
    image = Image.new("RGB", (100, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.line((15, 20, 80, 60), fill="black", width=3)
    image.save(source)
    results = []
    for threads in (1, 2):
        engine = StraidrEngine(tile=256, device="cpu", threads=threads)
        folder, rows, _ = run_batch([source], engine, tmp_path / "compare")
        assert rows[0]["status"] == "ok", rows
        assert rows[0]["performance"]["cpu_threads_requested"] == threads
        with Image.open(folder / "page-001/result.png") as output:
            results.append(np.array(output))
        print(f"Same input threads={threads}: {rows[0]['performance']}")
    diff = np.abs(results[0].astype(np.int16) - results[1].astype(np.int16))
    print(f"Thread output comparison: max_abs={diff.max()}, changed_pixels={np.count_nonzero(np.any(diff != 0, axis=2))}")
    # Threading may cause small numeric differences; do not assert bitwise equivalence.


def test_upstream_stays_clean_after_real_inference():
    import subprocess
    from lab.ai_config import SOURCE

    status = subprocess.check_output(
        ["git", "-C", str(SOURCE), "status", "--porcelain", "--untracked-files=all"],
        text=True,
    )
    assert not status.strip(), status


def test_second_real_model(tmp_path):
    from lab.ai_engine import gpu_validated
    device = os.environ.get("KITSUNESCAN_REAL_AI_DEVICE", "cpu")
    if device == "gpu" and not gpu_validated("strnet2"):
        pytest.skip("Run setup_strnet2.bat on GPU before second-model GPU verification")
    source = tmp_path / "second.png"
    image = Image.new("RGB", (137, 97), "white")
    ImageDraw.Draw(image).line((15, 20, 80, 60), fill="black", width=3)
    image.save(source)
    engine = StraidrEngine(name="strnet2", tile=256, device=device, threads=2,
                           preprocessing="sauvola", stitch="blend")
    folder, rows, archive = run_batch([source], engine, tmp_path / "results")
    assert rows[0]["status"] == "ok", rows
    assert rows[0]["engine"] == "strnet2"
    assert rows[0]["performance"]["device"].startswith(device)
    assert rows[0]["parameters"]["preprocessing"] == "sauvola"
    page = folder / "page-001"
    score = np.load(page / "score.npy", allow_pickle=False)
    assert score.shape == (97, 137) and np.isfinite(score).all()
    with Image.open(page / "mask.png") as mask:
        assert np.array_equal(np.array(mask) > 0, score >= 0.5)
    assert (page / "model_input.png").exists()
    print(f"STRnet2 real inference: {rows[0]['performance']}")


def test_real_color_first_pipeline(tmp_path):
    from lab.engines import ColorEngine
    from lab.preprocess import preprocess
    from lab.recompose import preview_cached
    device = os.environ.get("KITSUNESCAN_REAL_AI_DEVICE", "cpu")
    image = np.full((97, 137, 3), 185, np.uint8)
    image[10:13, 10:120] = (165, 145, 145)
    image[40:43, 15:115] = (50, 50, 50)
    source = tmp_path / "color.png"
    Image.fromarray(image).save(source)
    color = ColorEngine(colors=("red",), method="combined")
    expected = color.run(image)
    assert expected.mask.any()
    engine = StraidrEngine(tile=256, device=device, threads=2, mode="masked", preprocessing="adaptive",
                           window=101, color=color)
    folder, rows, archive = run_batch([source], engine, tmp_path / "results")
    assert rows[0]["status"] == "ok", rows
    page = folder / "page-001"
    def read(name):
        with Image.open(page / (name + ".png")) as img:
            return np.array(img)
    assert np.array_equal(read("original"), image)
    assert np.array_equal(read("color_result"), expected.image)
    assert np.array_equal(read("color_mask"), expected.mask)
    assert np.array_equal(read("model_input"), preprocess(expected.image, "adaptive", 101, 10, 0.2))
    assert np.array_equal(read("mask"), np.maximum(read("ai_mask"), expected.mask))
    assert np.array_equal(read("result")[read("mask") == 0], image[read("mask") == 0])
    assert rows[0]["parameters"]["color_preerase"]["method"] == "combined"
    result, mask = preview_cached(page, 0.5, "masked")
    assert np.array_equal(np.array(result), read("result"))
    assert np.array_equal(np.array(mask), read("mask"))
    assert rows[0]["performance"]["color_mask_pixels"] == int(np.count_nonzero(expected.mask))


def test_real_scaled_android_fusion(tmp_path):
    from lab.recompose import preview_cached
    source = tmp_path / "scaled.png"
    Image.new("RGB", (71, 47), "white").save(source)
    device = os.environ.get("KITSUNESCAN_REAL_AI_DEVICE", "cpu")
    engine = StraidrEngine(tile=256, device=device, threads=2, scale=1.5,
                           scale_window=True, preprocessing="adaptive",
                           stitch="android_blend", halo_override=64, mirror="none", padding="edge")
    folder, rows, _ = run_batch([source], engine, tmp_path / "runs")
    assert rows[0]["status"] == "ok", rows
    page = folder / "page-001"
    assert np.load(page / "score.npy", allow_pickle=False).shape == (71, 107)
    result, mask = preview_cached(page, .5, "masked")
    assert result.size == mask.size == (71,47)
    with Image.open(page/"result.png") as expected:
        assert np.array_equal(result, expected)
    print(f"Scaled rc5 fusion CPU/GPU smoke: {rows[0]['performance']}")
