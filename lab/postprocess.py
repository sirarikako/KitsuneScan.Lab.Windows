"""Shared P1 composition; no Paddle or eager OpenCV dependency.

Reference: Android Lab 4e08038e794ebd4a0a8c3ccf407dbc439ad7bac5,
QualityTuning.kt / QualityPostProcessor.kt.
"""
from dataclasses import dataclass, asdict
from time import perf_counter

import numpy as np

from .pipeline_config import CompositionConfig

P1_MASKS = ("ai_threshold_mask", "ai_replacement_mask", "ai_hard_erase_mask",
            "ai_expanded_mask", "actual_erased_mask", "added_ink_mask")
P1_DIAGNOSTICS = (*P1_MASKS, "composed_inference")
P2_DIAGNOSTICS = ("residual_cleanup_mask", "noise_cleanup_mask")
COMPOSITION_DIAGNOSTICS = (*P1_DIAGNOSTICS, *P2_DIAGNOSTICS)


@dataclass
class CompositionResult:
    image: np.ndarray
    mask: np.ndarray
    diagnostics: dict
    statistics: dict


def ink_mask(rgb):
    # BT.601 integer luma, maximum intermediate 65408 fits uint16.
    luma = rgb[..., 0].astype(np.uint16) * 77
    luma += rgb[..., 1].astype(np.uint16) * 150
    luma += rgb[..., 2].astype(np.uint16) * 29
    luma += 128
    return (luma >> 8) < 192


def validate_scores(score, check_cancel=lambda: None):
    if score.ndim != 2 or score.dtype != np.float32 or not all(score.shape):
        raise ValueError("Expected nonempty Float32 score grid")
    for y in range(0, score.shape[0], 256):
        check_cancel()
        rows = score[y:y + 256]
        if not np.isfinite(rows).all() or rows.min() < 0 or rows.max() > 1:
            raise ValueError("Invalid score values")


def compose(base, restored, score, policy=CompositionConfig(), *, model_input=None,
            diagnostics=False, check_cancel=lambda: None):
    """All paths share this pixel rule. Spatial modes require the entire grid.

    base: historical Windows original or color-preerased RGB.
    model_input: proven actual model RGB, independent of the composition base.
    The returned legacy FULL mask remains the threshold mask, not all pixels.
    """
    check_cancel()
    validate_scores(score, check_cancel)
    for rgb in (base, restored, model_input if model_input is not None else base):
        if rgb.dtype != np.uint8 or rgb.shape != (*score.shape, 3):
            raise ValueError("Expected aligned uint8 RGB")
    if policy.base == "model_input":
        if model_input is None:
            raise ValueError("Actual model input is unavailable for this snapshot")
        selected_base = model_input
    else:
        selected_base = base
    mode = policy.mode
    start = perf_counter()
    low = score >= np.float32(policy.threshold)
    radius = policy.effective_radius
    connected_distance = policy.effective_connected_distance
    needs_input_ink = ((connected_distance and policy.connected_restrict_near_original_ink)
                       or policy.residual_enabled
                       or (policy.noise_enabled and policy.noise_require_near_ai_erased))
    if needs_input_ink and model_input is None:
        raise ValueError("Actual model input is required for P2 ink evidence")
    input_ink = ink_mask(model_input) if needs_input_ink else None
    # FULL and the ordinary MASKED path do not need any additional masks
    # when the worker or a cropped non-spatial preview requests only pixels.
    if not diagnostics and not policy.has_spatial and mode in ("full", "masked"):
        if mode == "full":
            result = restored
        else:
            result = selected_base.copy()
            result[low] = restored[low]
        check_cancel()
        return CompositionResult(result, low.astype(np.uint8) * 255, {}, {})
    hard = (low.copy() if mode == "hard_erase" else
            score >= np.float32(policy.hard_erase_threshold) if mode == "hybrid" else
            np.zeros_like(low))
    replacement = (low & ~hard) if mode in ("masked", "hybrid") else np.zeros_like(low)
    expanded = None
    if policy.has_expansion:
        if connected_distance:
            from .spatial import connected_expansion
            def dilate(mask):
                return connected_expansion(mask, score, input_ink, policy, check_cancel)
        else:
            import cv2
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
            def dilate(mask):
                check_cancel()
                result = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
                check_cancel()
                return result
        expanded = np.zeros_like(low)
        if mode == "masked" or (mode == "hybrid" and policy.expansion_target != "hard_erase_only"):
            replacement = dilate(low)
            expanded |= replacement
        if mode == "hard_erase" or (mode == "hybrid" and policy.expansion_target != "replacement_only"):
            hard = dilate(hard)
            expanded |= hard
    replacement &= ~hard
    expansion_ms = (perf_counter() - start) * 1000
    check_cancel()
    start = perf_counter()
    if mode == "full":
        result = restored
    else:
        result = selected_base.copy()
        result[replacement] = restored[replacement]
        result[hard] = 255
    mask = (low if mode == "full" else replacement | hard).astype(np.uint8) * 255
    composition_ms = (perf_counter() - start) * 1000
    check_cancel()
    residual = noise = None
    near_ms = residual_ms = noise_ms = 0.0
    if policy.residual_enabled or policy.noise_enabled:
        from .spatial import ai_erased_neighborhood, clean_components
        if mode == "full":
            result = restored.copy()
        near_distance = max(policy.residual_max_neighbor_distance if policy.residual_enabled else 0,
                            policy.noise_max_neighbor_distance if policy.noise_enabled and policy.noise_require_near_ai_erased else 0)
        near = None
        if near_distance:
            start = perf_counter()
            near = ai_erased_neighborhood(input_ink, ink_mask(restored), near_distance, check_cancel)
            near_ms = (perf_counter() - start) * 1000
        if policy.residual_enabled:
            start = perf_counter()
            residual = (clean_components(ink_mask(result), score, policy.residual_max_component_area,
                                         near, policy.residual_max_neighbor_distance,
                                         policy.residual_min_candidate_score, policy.residual_min_score_pixel_ratio,
                                         True, check_cancel) if near is not None else np.zeros_like(low))
            result[residual] = 255
            mask[residual] = 255
            residual_ms = (perf_counter() - start) * 1000
        if policy.noise_enabled:
            start = perf_counter()
            noise = (clean_components(ink_mask(result), score, policy.noise_max_area,
                                      near if policy.noise_require_near_ai_erased else None,
                                      policy.noise_max_neighbor_distance, 0, policy.noise_min_score_evidence,
                                      False, check_cancel)
                     if not policy.noise_require_near_ai_erased or near is not None else np.zeros_like(low))
            result[noise] = 255
            mask[noise] = 255
            noise_ms = (perf_counter() - start) * 1000
    check_cancel()
    if not diagnostics:
        return CompositionResult(result, mask, {}, {})
    start = perf_counter()
    before = input_ink if input_ink is not None else ink_mask(base if model_input is None else model_input)
    after = ink_mask(result)
    erased, added = before & ~after, ~before & after
    masks = {"ai_threshold_mask": low, "actual_erased_mask": erased, "added_ink_mask": added}
    if mode in ("masked", "hybrid"):
        masks["ai_replacement_mask"] = replacement
    if mode in ("hard_erase", "hybrid"):
        masks["ai_hard_erase_mask"] = hard
    if expanded is not None:
        masks["ai_expanded_mask"] = expanded
    if residual is not None:
        masks["residual_cleanup_mask"] = residual
    if noise is not None:
        masks["noise_cleanup_mask"] = noise
    count = lambda m: int(np.count_nonzero(m))
    stats = {"algorithm": "android-p2" if connected_distance or residual is not None or noise is not None else "android-p1-v2", "original_ink_pixels": count(before),
             "remaining_ink_pixels": count(after), "actual_erased_ink_pixels": count(erased),
             "added_ink_pixels": count(added), "mask_pixels": {k: count(v) for k, v in masks.items()},
             "effective_dilation_radius": radius, "effective_connected_distance": connected_distance,
             "expansion_ms": expansion_ms, "cleanup_neighborhood_ms": near_ms,
             "residual_cleanup_ms": residual_ms, "noise_cleanup_ms": noise_ms,
             "composition_ms": composition_ms,
             "ink_reference": "model_input" if model_input is not None else "legacy_base_unverified_model_input",
             "composition_base": policy.base, "requested_policy": asdict(policy),
             "effective_expansion_target": (policy.expansion_target if mode == "hybrid" else
                 "replacement_only" if mode == "masked" else "hard_erase_only") if policy.has_expansion else None}
    images = {name: value.astype(np.uint8) * 255 for name, value in masks.items()}
    images["composed_inference"] = result
    stats["statistics_ms"] = (perf_counter() - start) * 1000
    check_cancel()
    return CompositionResult(result, mask, images, stats)
