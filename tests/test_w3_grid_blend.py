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
