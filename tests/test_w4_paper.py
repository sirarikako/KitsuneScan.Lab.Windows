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
