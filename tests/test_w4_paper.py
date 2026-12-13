import numpy as np
import pytest
from lab.paper import analyze, enhance_color, EnhancementConfig, PaperConfig, prepare_paper

def gray(v):
    return np.repeat(np.asarray(v,dtype=np.uint8)[...,None],3,axis=2)

def text_page(paper):
    y,x=np.indices((384,320))
    image=np.broadcast_to(np.asarray(paper,np.uint8),(384,320,3)).copy()
    image[(x%12<3)&(y%24<8)]=20
    image[(x%12==3)&(y%24<8)]=175
    return image

@pytest.mark.parametrize("paper,state,reason",[
    (255,"WHITE_BACKGROUND","EVEN_WHITE"),(248,"WHITE_BACKGROUND","EVEN_WHITE"),
    (215,"RAW_LIKE","BACKGROUND_TOO_DARK"),((248,238,201),"RAW_LIKE","BACKGROUND_COLOR_CAST"),
    (240,"UNCERTAIN","BORDERLINE")])
def test_rc5_analyzer(paper,state,reason):
    image=text_page(paper)
    result=analyze(image)
    assert result["state"]==state
    assert reason in result["reasons"]
    prepared, method, report=prepare_paper(image,PaperConfig("auto"),"adaptive")
    assert method=="none"
    assert report["changed"]==(state=="RAW_LIKE")
    if not report["changed"]:
        assert prepared is image

def test_binary_shadow_and_small():
    y,x=np.indices((384,320))
    assert analyze(gray(np.where((x%20<4)&(y%20<10),0,255)))["state"]=="BINARIZED"
    shadow=analyze(gray(np.where(x<80,90,250)))
    assert shadow["reasons"]==["POSSIBLE_SHADOW"]
    assert shadow["metrics"]["largestShadowRegionTiles"]==16
    assert analyze(np.full((8,8,3),255,np.uint8))["reasons"]==["INSUFFICIENT_SAMPLES"]

def test_enhance_preserves_shape_color_and_input():
    image=np.full((100,180,3),180,np.uint8)
    image[45:55,60:120]=(150,30,30)
    before=image.copy()
    result=enhance_color(image)
    assert np.array_equal(image,before)
    assert result.shape==image.shape and result.dtype==np.uint8
    assert result[5,5].min()>=245
    assert result[50,90,0]>result[50,90,1]

def test_cancel():
    def cancel(): raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError,match="cancelled"):
        analyze(text_page(255),cancel)
    with pytest.raises(RuntimeError,match="cancelled"):
        enhance_color(text_page(255),check_cancel=cancel)


@pytest.mark.parametrize("mode,factor", [("auto",1),("auto",1.5),("gaussian_binary",1.5),("none",1)])
def test_paper_batch_snapshot_and_cache(tmp_path,monkeypatch,mode,factor):
    import json
    import zipfile
    from pathlib import Path
    from PIL import Image
    from lab import ai_engine
    from lab.ai_engine import StraidrEngine
    from lab.experiment import run_batch
    from lab.recompose import preview_cached,export_cached
    from lab.preferences import DEFAULTS
    from app import PAPER_KEYS,paper_config
    assert paper_config([DEFAULTS[k] for k in PAPER_KEYS])==PaperConfig()
    image=text_page(215)[::4,::4].copy()
    source=tmp_path/"input.png"
    Image.fromarray(image).save(source)
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps({"weight_sha256":"f"*64}))
    monkeypatch.setattr(ai_engine,"MANIFEST",manifest)
    monkeypatch.setattr(StraidrEngine,"python",lambda self:Path("unused"))
    calls=[]
    def worker(command,*args,**kwargs):
        calls.append(command)
        def path(flag): return Path(command[command.index(flag)+1])
        with Image.open(path("--model-input") if "--model-input" in command else path("--input")) as im:
            actual=np.array(im)
        Image.fromarray(255-actual).save(path("--raw-output"))
        np.save(path("--score-output"),np.full(actual.shape[:2],.7,np.float32))
        path("--metrics").write_text("{}")
    monkeypatch.setattr(ai_engine,"run_worker",worker)
    engine=StraidrEngine(scale=factor,paper=PaperConfig(mode),preprocessing="sauvola",mode="masked")
    folder,rows,_=run_batch([source],engine,tmp_path/"runs")
    assert rows[0]["status"]=="ok",rows
    page=folder/"page-001"
    actual=rows[0]["performance"]["paper_analysis"]["actual"]
    assert actual==("color_enhancement" if mode=="auto" else mode)
    assert rows[0]["performance"]["actual_model_input_method"]==("adaptive" if mode=="gaussian_binary" else "none")
    assert rows[0]["artifact_contract"]["model_input"]=="model_input.png"
    assert rows[0]["artifact_contract"]["composition_base"]==("paper_inference.png" if mode=="auto" else "inference_original.png" if factor!=1 else "original.png")
    assert rows[0]["inference_snapshot"]["configuration"]["paper"]["mode"]==mode
    result,mask=preview_cached(page,.5,"masked")
    with Image.open(page/"result.png") as expected:
        assert np.array_equal(result,expected)
    archive=export_cached(page,tmp_path/"variants",.9,"masked")
    with zipfile.ZipFile(archive) as z:
        summary=json.loads(z.read("summary.json"))[0]
        assert summary["inference_snapshot"]==rows[0]["inference_snapshot"]
    assert len(calls)==1
