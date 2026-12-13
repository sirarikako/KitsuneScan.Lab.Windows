"""P2 spatial primitives (Android rc5 SpatialCleanup.kt), full inference grid."""
import numpy as np


def connected_expansion(base, score, input_ink, policy, check_cancel=lambda: None):
    import cv2
    check_cancel()
    seeds = base & (score >= np.float32(policy.connected_seed_threshold))
    if not seeds.any():
        return base.copy()
    allowed = score >= np.float32(policy.connected_candidate_threshold)
    kernel = np.ones((3, 3), np.uint8)
    if policy.connected_restrict_near_original_ink:
        if input_ink is None:
            raise ValueError("Actual model input is required for connected ink restriction")
        allowed &= cv2.dilate(input_ink.astype(np.uint8), kernel).astype(bool)
    visited = seeds.copy()
    frontier = seeds
    for _ in range(policy.connected_max_distance):
        check_cancel()
        frontier = cv2.dilate(frontier.astype(np.uint8), kernel).astype(bool)
        frontier &= allowed
        frontier &= ~visited
        if not frontier.any():
            break
        visited |= frontier
    check_cancel()
    # Non-seed base pixels survive but never provide zero-distance growth.
    return base | visited


def ai_erased_neighborhood(input_ink, raw_ink, distance, check_cancel=lambda: None):
    """Exact Chebyshev distance + 1; zero outside the bounded neighborhood."""
    import cv2
    check_cancel()
    seeds = input_ink & ~raw_ink
    if not seeds.any():
        return None
    d = cv2.distanceTransform((~seeds).astype(np.uint8), cv2.DIST_C, 3)
    check_cancel()
    result = np.zeros(seeds.shape, np.uint8)
    for y in range(0, seeds.shape[0], 256):
        check_cancel()
        rows = d[y:y + 256]
        result[y:y + 256] = np.where(rows <= distance, rows + 1, 0).astype(np.uint8)
    return result


def clean_components(ink, score, max_area, near, near_distance, candidate_score,
                     min_evidence, ratio_evidence, check_cancel=lambda: None):
    import cv2
    check_cancel()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S)
    check_cancel()
    areas = stats[:, cv2.CC_STAT_AREA]
    eligible = (areas > 0) & (areas <= max_area)
    eligible[0] = False
    if not eligible.any():
        return np.zeros_like(ink)
    if near is not None:
        close = (near > 0) & (near <= near_distance + 1) & eligible[labels]
        close_counts = np.bincount(labels[close], minlength=n)
        eligible &= close_counts > 0
        del close, close_counts
    if not eligible.any():
        return np.zeros_like(ink)
    check_cancel()
    selected = eligible[labels]
    ids = labels[selected]
    values = score[selected]
    del selected
    if ratio_evidence:
        evidence = np.bincount(ids[values >= np.float32(candidate_score)], minlength=n)
    else:
        # Kotlin accumulates a double sum, then converts the mean to Float.
        evidence = np.bincount(ids, weights=values, minlength=n)
    del ids, values
    candidates = np.flatnonzero(eligible)
    ratio = (evidence[candidates] / areas[candidates]).astype(np.float32)
    eligible[candidates] = ratio >= np.float32(min_evidence)
    check_cancel()
    return eligible[labels]
