"""Scale rounding and independent whole-grid fusion reference."""
import numpy as np
import pytest
from ai_worker import tiled_predict
from lab.grid import plan_inference, effective_window, resize_rgb, resize_mask
from lab.pipeline_config import InferenceConfig


@pytest.mark.parametrize("factor,expected", [(1,(7,11)),(1.5,(11,17)),(2,(14,22)),(2.5,(18,28))])
def test_scale_odd_size_and_restore(factor,expected):
    cfg = InferenceConfig(scale=factor)
    p = plan_inference(7,11,cfg)
    assert (p.width,p.height) == expected
    image = np.zeros((11,7,3),np.uint8)
    up = resize_rgb(image,p.width,p.height,"bicubic")
    assert up.shape == (p.height,p.width,3)
    assert resize_rgb(up,7,11,"lanczos4").shape == image.shape
    mask = np.zeros((p.height,p.width),np.uint8)
    mask[0,0] = 255
    assert set(np.unique(resize_mask(mask,7,11))) <= {0,255}


def test_scale_window_and_resource_guard():
    assert effective_window(101,1.5,True) == 153
    assert effective_window(151,2.5,True) == 379
    assert effective_window(101,2,False) == 101
    with pytest.raises(ValueError):
        plan_inference(4000,3000,InferenceConfig(scale=2.5))
    with pytest.raises(ValueError):
        InferenceConfig(tile=256,halo_override=128)
    assert InferenceConfig(tile=512,preset="upstream").halo == 106
    assert InferenceConfig(tile=512,preset="upstream",halo_override=64,mirror="none",padding="edge").effective_mirror == "none"


@pytest.mark.parametrize("stitch",["android_blend","float_blend"])
@pytest.mark.parametrize("tile,halo",[(256,64),(256,106),(512,192)])
def test_band_matches_independent_full_grid(stitch,tile,halo):
    step=tile-2*halo
    h,w=step+9,2*step+13
    image=np.zeros((h,w,3),np.uint8)
    rng=np.random.default_rng(13)
    outputs=[]
    def predictor(p):
        rgb=rng.random(p.shape,dtype=np.float32)
        score=rng.random(p.shape[:2],dtype=np.float32)
        outputs.append((rgb,score))
        return rgb,score
    got,gs=tiled_predict(image,predictor,tile,halo,stitch=stitch)
    margin=32
    acc=np.zeros((h,w,5),np.float32)
    n=step+64
    weights=np.array([min(1,(min(i,n-1-i)+.5)/64) for i in range(n)],np.float32)
    i=0
    for y in range(0,h,step):
        for x in range(0,w,step):
            rgb,score=outputs[i];i+=1
            for gy in range(max(0,y-margin),min(h,y+step+margin)):
                for gx in range(max(0,x-margin),min(w,x+step+margin)):
                    iy,ix=gy-y+halo,gx-x+halo
                    weight=weights[gy-y+margin]*weights[gx-x+margin]
                    colors=rgb[iy,ix]
                    colors=np.rint(colors.astype(np.float64)*255).astype(np.float32) if stitch=="android_blend" else colors*np.float32(255)
                    acc[gy,gx,:3]+=colors*weight
                    acc[gy,gx,3]+=score[iy,ix]*weight
                    acc[gy,gx,4]+=weight
    expected=np.rint(acc[...,:3]/acc[...,4,None]).clip(0,255).astype(np.uint8)
    assert np.array_equal(got,expected)
    assert np.array_equal(gs,acc[...,3]/acc[...,4])


@pytest.mark.parametrize("factor,with_color", [(1.5, False), (2, True), (2.5, False)])
def test_scaled_batch_cache_and_grid_contract(tmp_path, monkeypatch, factor, with_color):
    import json
    import zipfile
    from pathlib import Path
    from PIL import Image
    from lab import ai_engine
    from lab.ai_engine import StraidrEngine
    from lab.engines import ColorEngine
    from lab.experiment import run_batch
    from lab.recompose import preview_cached, export_cached
    from lab.preprocess import preprocess
    image = np.full((23, 31, 3), 180, np.uint8)
    image[3:5, 4:20] = (230, 30, 30)
    source = tmp_path / "input.png"
    Image.fromarray(image).save(source)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"weight_sha256": "f"*64}))
    monkeypatch.setattr(ai_engine, "MANIFEST", manifest)
    monkeypatch.setattr(StraidrEngine, "python", lambda self: Path("unused"))
    calls = []
    def worker(command, *args, **kwargs):
        calls.append(command)
        def path(flag):
            return Path(command[command.index(flag)+1])
        with Image.open(path("--input")) as im:
            base = np.array(im)
        with Image.open(path("--model-input")) as im:
            model = np.array(im)
        raw = 255-model
        score = np.full(base.shape[:2], .3, np.float32)
        score[2:9, 3:10] = .8
        Image.fromarray(raw).save(path("--raw-output"))
        np.save(path("--score-output"), score)
        path("--metrics").write_text("{}")
    monkeypatch.setattr(ai_engine, "run_worker", worker)
    color = ColorEngine(colors=("red",)) if with_color else None
    engine = StraidrEngine(scale=factor, interpolation="lanczos4", scale_window=True,
                           tile=256, halo_override=96, mirror="horizontal_flip", padding="edge",
                           color=color, preprocessing="adaptive", window=51, mode="masked")
    folder, rows, _ = run_batch([source], engine, tmp_path / "runs")
    assert rows[0]["status"] == "ok", rows
    page = folder / "page-001"
    def read(name):
        with Image.open(page/(name+".png")) as im:
            return np.array(im)
    plan = plan_inference(31, 23, engine.inference_config)
    assert rows[0]["artifact_contract"]["grids"]["INFERENCE"] == {"width": plan.width, "height": plan.height}
    assert rows[0]["artifact_contract"]["grids"]["BASE"] == {"width": 31, "height": 23}
    assert read("inference_original").shape[:2] == (plan.height, plan.width)
    base = read("color_result") if color else read("inference_original")
    model = preprocess(base, "adaptive", 51, 10, .2, effective_window=effective_window(51,factor,True))
    assert np.array_equal(read("model_input"), model)
    assert read("result").shape == image.shape
    assert np.array_equal(read("result"), resize_rgb(read("composed_inference"), 31, 23, "lanczos4"))
    assert np.array_equal(read("mask"), resize_mask(read("combined_inference_mask"),31,23))
    assert np.array_equal(read("changed") > 0, np.any(image != read("result"), axis=2))
    result, mask = preview_cached(page, .5, "masked")
    assert np.array_equal(result, read("result"))
    assert np.array_equal(mask, read("mask"))
    archive = export_cached(page, tmp_path / "variants", .7, "hard_erase")
    with zipfile.ZipFile(archive) as z:
        summary = json.loads(z.read("summary.json"))[0]
        assert summary["inference_snapshot"] == rows[0]["inference_snapshot"]
        assert z.read("page-001/score.npy") == (page/"score.npy").read_bytes()
    assert len(calls) == 1
    assert calls[0][calls[0].index("--halo")+1] == "96"
