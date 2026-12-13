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
