"""P2 rc5 fixtures and independent BFS / cache regression."""
from collections import deque
import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image
from lab.pipeline_config import CompositionConfig
from lab.postprocess import compose
from lab.spatial import connected_expansion, ai_erased_neighborhood
from lab.recompose import preview_cached, export_cached, clear_spatial_cache, spatial_cache_info


def rgb(gray):
    return np.repeat(np.asarray(gray, np.uint8)[..., None], 3, axis=2)


def reference(seeds, allow, limit):
    h, w = seeds.shape
    dist = np.full((h, w), -1, np.int16)
    q = deque()
    for y, x in zip(*np.where(seeds)):
        dist[y, x] = 0
        q.append((y, x))
    while q:
        y, x = q.popleft()
        if dist[y, x] >= limit:
            continue
        for yy in range(max(0, y-1), min(h, y+2)):
            for xx in range(max(0, x-1), min(w, x+2)):
                if dist[yy, xx] < 0 and allow[yy, xx]:
                    dist[yy, xx] = dist[y, x] + 1
                    q.append((yy, xx))
    return dist


@pytest.mark.parametrize("restricted", [False, True])
def test_connected_matches_independent_bfs(restricted):
    rng = np.random.default_rng(25)
    levels = np.array([0, .1, .4, .6, .8, 1], np.float32)
    for h, w in [(1, 1), (1, 31), (17, 1), (5, 7), (17, 31)]:
        for _ in range(30):
            score = rng.choice(levels, (h, w))
            ink = rng.random((h, w)) < .25
            distance = int(rng.integers(1, 13))
            p = CompositionConfig(mode="masked", expansion_mode="hysteresis_connected",
                                  connected_max_distance=distance, connected_restrict_near_original_ink=restricted)
            base = score >= .5
            seeds = base & (score >= .8)
            allow = score >= .1
            if restricted:
                near = np.zeros_like(ink)
                for y, x in zip(*np.where(ink)):
                    near[max(0,y-1):min(h,y+2),max(0,x-1):min(w,x+2)] = True
                allow &= near
            dist = reference(seeds, allow, distance)
            assert np.array_equal(connected_expansion(base, score, ink, p), base | (dist >= 0))
            raw = rng.random((h, w)) < .75
            seed = ink & ~raw
            expected = reference(seed, np.ones_like(ink), distance) + 1
            actual = ai_erased_neighborhood(ink, raw, distance)
            assert actual is None if not seed.any() else np.array_equal(actual, expected)


def test_barrier_and_nonseed_base():
    score = np.array([[.9,.2,.2,.2,.05,.2,.6,.2]], np.float32)
    base = rgb(np.zeros((1,8), np.uint8))
    raw = rgb(np.full((1,8),130,np.uint8))
    policy = CompositionConfig(.5, "masked", expansion_mode="hysteresis_connected",
                               connected_max_distance=2, connected_restrict_near_original_ink=False)
    assert compose(base, raw, score, policy, model_input=base).image[0,:,0].tolist() == [130,130,130,0,0,0,130,0]


def test_cleanup_area_distance_evidence_and_order():
    base = np.full((1,15),255,np.uint8)
    raw = base.copy()
    score = np.zeros((1,15),np.float32)
    base[0,[0,2,4,6,7,8,9,12]] = 0
    raw[0,[2,4,6,7,8,9,12]] = 0
    score[0,[0,2,6,7,8,9,12]] = .4
    p = CompositionConfig(mode="full", residual_enabled=True, residual_max_neighbor_distance=8,
                          residual_max_component_area=2, noise_enabled=True, noise_max_area=1,
                          noise_require_near_ai_erased=False)
    out = compose(rgb(base), rgb(raw), score, p, model_input=rgb(base), diagnostics=True)
    assert out.diagnostics["residual_cleanup_mask"][0,2] == 255
    assert out.diagnostics["noise_cleanup_mask"][0,12] == 255
    assert out.image[0,4,0] == out.image[0,6,0] == 0
    assert not np.any(out.diagnostics["residual_cleanup_mask"] & out.diagnostics["noise_cleanup_mask"])
    s = out.statistics
    assert s["original_ink_pixels"] - s["actual_erased_ink_pixels"] + s["added_ink_pixels"] == s["remaining_ink_pixels"]


def test_diagonal_and_ratio_vs_mean():
    base = np.full((5,5),255,np.uint8)
    raw = base.copy()
    score = np.zeros((5,5),np.float32)
    base[0,0] = 0
    for i in (1,2,3):
        base[i,i] = raw[i,i] = 0
    score[1,1] = .6
    p = CompositionConfig(mode="full", residual_enabled=True, residual_min_candidate_score=.5,
                          residual_max_neighbor_distance=4, residual_max_component_area=3,
                          residual_min_score_pixel_ratio=.34)
    def run(policy):
        return compose(rgb(base), rgb(raw), score, policy, model_input=rgb(base)).image
    assert run(p)[1,1,0] == 0
    assert run(replace(p,residual_min_score_pixel_ratio=.33))[3,3,0] == 255
    noise = replace(p,residual_enabled=False,noise_enabled=True,noise_max_area=3,noise_min_score_evidence=.2)
    assert run(noise)[3,3,0] == 255
    assert run(replace(noise,noise_max_area=2))[3,3,0] == 0


def test_cache_reuses_full_grid_for_pan_diagnostic_and_export(tmp_path, monkeypatch):
    from lab import recompose
    clear_spatial_cache()
    page = tmp_path / "old" / "page-001"
    page.mkdir(parents=True)
    base = np.zeros((12,12,3),np.uint8)
    raw = np.full_like(base,130)
    score = np.full((12,12),.2,np.float32)
    score[6,2] = .9
    for name, arr in (("original",base),("ai_raw",raw)):
        Image.fromarray(arr).save(page/f"{name}.png")
    np.save(page/"score.npy",score)
    (page/"metadata.json").write_text(json.dumps({"parameters":{"mask_semantics":"handwriting_mean_direct_v2",
        "preprocessing":"none","threshold":.5,"mode":"masked"}}))
    p = CompositionConfig(.5,"masked",expansion_mode="hysteresis_connected",connected_max_distance=4)
    original = recompose.compose
    calls = []
    def counted(*args,**kwargs):
        calls.append(1)
        return original(*args,**kwargs)
    monkeypatch.setattr(recompose,"compose",counted)
    try:
        preview_cached(page,.5,"masked",zoom=2,policy=p)
        _,_,diag = preview_cached(page,.5,"masked",x=75,y=50,zoom=3,policy=p,diagnostic="ai_expanded_mask")
        assert diag is not None
        export_cached(page,tmp_path/"out",.5,"masked",policy=p)
        assert len(calls) == 1 and spatial_cache_info()["hits"] == 2
        assert spatial_cache_info()["bytes"] <= 512*1024*1024
        preview_cached(page,.5,"masked",policy=replace(p,connected_max_distance=3))
        assert len(calls) == 2
    finally:
        clear_spatial_cache()


def test_p2_cancel_during_frontier():
    score = np.full((41,37),.2,np.float32)
    score[0,0] = .9
    p = CompositionConfig(expansion_mode="hysteresis_connected",connected_max_distance=12,
                          connected_restrict_near_original_ink=False)
    checks = 0
    def cancel():
        nonlocal checks
        checks += 1
        if checks > 3:
            raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError,match="cancelled"):
        connected_expansion(score>=.5,score,None,p,cancel)
