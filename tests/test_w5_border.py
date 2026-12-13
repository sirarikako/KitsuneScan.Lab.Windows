import numpy as np
import pytest
from dataclasses import replace
from lab.border_options import BorderConfig
from lab.border import clean_edges,is_smooth_shadow,paper_samples
from lab.border_rays import connected,profiles,boundary,INK,OUTSIDE


def sheet():
    image=np.full((400,500,3),250,np.uint8)
    image[:,0:7]=20
    image[140:143,80:350]=15
    image[200:203,50:450]=(180,20,20)
    return image


@pytest.mark.parametrize("profile,dynamic",[(False,False),(True,False),(True,True)])
def test_edge_removal_and_center_protection(profile,dynamic):
    image=sheet()
    before=image.copy()
    opts=BorderConfig(remove_border=True,profile_enabled=profile,boundary_enabled=dynamic)
    result,report,images=clean_edges(image,image,opts)
    assert np.array_equal(image,before)
    assert result.shape==image.shape
    assert np.array_equal(result[:,30:],image[:,30:])
    assert result[30:370,:5].min()>=240
    assert report["removed"]==np.count_nonzero(images["border_cleanup_mask"])
    assert report["removed"]>0
    assert set(np.unique(images["border_cleanup_mask"]))<={0,255}


def test_thin_rule_and_colored_content_preserved():
    image=np.full((400,500,3),250,np.uint8)
    image[80:320,:2]=15
    image[20:90,-4:]=(190,20,20)
    result,report,_=clean_edges(image,image,BorderConfig(remove_border=True))
    assert np.array_equal(result,image)


def test_legacy_default_and_unreliable_paper():
    image=sheet()
    assert clean_edges(image,image)[0] is image
    dark=np.full((100,100,3),40,np.uint8)
    result,report,_=clean_edges(dark,dark,BorderConfig(remove_border=True,compensate_shadow=True))
    assert result is dark
    assert report["borderSkip"]=="unreliable_light_paper"


def test_shadow_and_noise_do_not_mutate_input():
    assert is_smooth_shadow(np.linspace(160,250,11).astype(int),250)
    assert not is_smooth_shadow(np.array([20]*5+[250]*6),250)
    image=np.full((400,500,3),250,np.uint8)
    for x in range(11):image[:,x]=150+10*x
    image[100:110,:4]=10
    before=image.copy()
    result,report,images=clean_edges(image,image,BorderConfig(compensate_shadow=True,diagnose_noise=True))
    assert np.array_equal(image,before)
    assert np.array_equal(result[:,30:],before[:,30:])
    assert np.array_equal(result[100:110,:4],before[100:110,:4])
    assert report["shadowPixels"]>0
    assert not images["edge_noise_removed_mask"].any()
    assert report["removed"]==0


def test_cancel():
    def cancel():raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError,match="cancelled"):
        clean_edges(sheet(),sheet(),BorderConfig(remove_border=True),cancel)


def test_document_prepare_preserves_legacy_method_with_independent_edges():
    from lab.paper import PaperConfig,prepare_document
    image=sheet()
    result,method,report,images=prepare_document(image,PaperConfig(border=BorderConfig(remove_border=True)),"adaptive")
    assert method=="adaptive" and report["edgeChanged"]
    assert report["border"]["removed"]>0
    assert images["enhanced_after_border_cleanup"].shape==image.shape
    assert np.array_equal(result,images["enhanced_after_border_cleanup"])


@pytest.mark.parametrize("mode",["v1","v2","v3"])
def test_each_detector_independently(mode):
    image=sheet()
    opts=BorderConfig(remove_border=True,connected=mode=="v1",profile_enabled=mode=="v2",boundary_enabled=mode=="v3")
    result,report,images=clean_edges(image,image,opts)
    assert report["removed"]>0
    if mode=="v1":
        assert report["connectedRemoved"]>0 and report["profileRemoved"]==0
    elif mode=="v2":
        assert report["profileRemoved"]>0 and report["connectedRemoved"]==0
    else:
        assert report["exteriorRemoved"]>0 and report["candidates"]==0
        assert np.count_nonzero(images["exterior_background_mask"])>=report["exteriorRemoved"]
    assert np.array_equal(result[:,30:],image[:,30:])


def test_paired_warm_paper_and_no_shadow_candidate():
    original=np.full((400,500,3),(210,178,155),np.uint8)
    original[30:370,:7]=20
    enhanced=np.full_like(original,250)
    enhanced[30:370,:7]=20
    opts=BorderConfig(remove_border=True,compensate_shadow=True,boundary_enabled=False)
    result,report,images=clean_edges(original,enhanced,opts)
    assert report["borderPaperSource"]=="paired_enhanced_white"
    assert report["pairedPaperCoverage"]>=.95
    assert report["shadowSkip"]=="unreliable_original_shadow_paper"
    assert "edge_shadow_gain_map" not in images
    assert np.all(result[30:370,:7]==250)


def test_ui_preview_and_edge_preferences(tmp_path):
    from PIL import Image
    from app import DOCUMENT_KEYS,paper_config,preview_stages
    from lab.preferences import LabPreferences
    source=tmp_path/"input.png"
    Image.fromarray(sheet()).save(source)
    store=LabPreferences(tmp_path/"prefs.json")
    values=store.update({"border_remove_border":True,"border_connected":False,"border_profile_enabled":False,
                         "border_boundary_enabled":True,"border_max_search_percent":6.2})
    cfg=paper_config([values[k] for k in DOCUMENT_KEYS])
    assert cfg.border.remove_border and cfg.border.boundary_enabled and not cfg.border.connected
    assert cfg.border.max_search_percent==6.2
    assert store.load()==values
    _,_,gallery,status=preview_stages([str(source)],0,"strnet2",False,["red"],50,0,"combined",
                           "none",51,10,.2,"1","bicubic",False,0,"preset","preset",512,"fast","blend",
                           *[values[k] for k in DOCUMENT_KEYS])
    assert "边缘清理" in status
    assert any("V3 外部背景" in name for _,name in gallery)


def test_edge_snapshot_recomposition_does_not_repeat_preprocessing(tmp_path,monkeypatch):
    import json,zipfile
    from pathlib import Path
    from PIL import Image
    from lab import ai_engine
    from lab.paper import PaperConfig
    from lab.ai_engine import StraidrEngine
    from lab.experiment import run_batch
    from lab.recompose import preview_cached,export_cached
    source=tmp_path/"input.png"
    Image.fromarray(sheet()).save(source)
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps({"weight_sha256":"f"*64}))
    monkeypatch.setattr(ai_engine,"MANIFEST",manifest)
    monkeypatch.setattr(StraidrEngine,"python",lambda self:Path("unused"))
    calls=[]
    def worker(command,*args,**kwargs):
        calls.append(command)
        def path(flag):return Path(command[command.index(flag)+1])
        with Image.open(path("--input")) as im: actual=np.array(im)
        Image.fromarray(actual).save(path("--raw-output"))
        np.save(path("--score-output"),np.full(actual.shape[:2],.7,np.float32))
        path("--metrics").write_text("{}")
    monkeypatch.setattr(ai_engine,"run_worker",worker)
    engine=StraidrEngine(scale=1.5,paper=PaperConfig(border=BorderConfig(remove_border=True)),mode="masked")
    folder,rows,_=run_batch([source],engine,tmp_path/"runs")
    assert rows[0]["status"]=="ok",rows
    page=folder/"page-001"
    contract=rows[0]["artifact_contract"]
    assert contract["composition_base"]=="paper_inference.png"
    assert rows[0]["performance"]["paper_analysis"]["border"]["removed"]>0
    assert rows[0]["inference_snapshot"]["configuration"]["paper"]["border"]["remove_border"]
    with Image.open(page/"border_cleanup_mask.png") as img:assert img.size==(500,400)
    def no_prep(*args,**kwargs):raise AssertionError("repeated paper preparation")
    monkeypatch.setattr(ai_engine,"prepare_document",no_prep)
    result,mask=preview_cached(page,.5,"masked")
    with Image.open(page/"result.png") as expected:assert np.array_equal(result,expected)
    archive=export_cached(page,tmp_path/"variants",.9,"masked")
    with zipfile.ZipFile(archive) as z:
        summary=json.loads(z.read("summary.json"))[0]
        assert summary["inference_snapshot"]==rows[0]["inference_snapshot"]
        assert z.read("page-001/border_cleanup_mask.png")== (page/"border_cleanup_mask.png").read_bytes()
    assert len(calls)==1
