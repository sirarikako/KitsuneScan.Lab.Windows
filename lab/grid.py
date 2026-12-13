"""Explicit BASE/INFERENCE geometry and conservative host-memory preflight."""
from dataclasses import dataclass
import math

MAX_INFERENCE_PIXELS = 40_000_000
MAX_ESTIMATED_BYTES = 6 * 1024**3


@dataclass(frozen=True)
class ScalePlan:
    base_width: int
    base_height: int
    width: int
    height: int
    estimated_peak_bytes: int


def round_positive(value):
    return math.floor(value + .5)


def effective_window(window, factor, adjust):
    if not 11 <= window <= 151 or window % 2 != 1 or factor not in (1,1.5,2,2.5):
        raise ValueError("Invalid scale window")
    if not adjust:
        return window
    rounded = round_positive(window * factor)
    return rounded if rounded % 2 else rounded + 1


def plan_inference(width, height, config):
    if width <= 0 or height <= 0:
        raise ValueError("Invalid base size")
    w, h = round_positive(width * config.scale), round_positive(height * config.scale)
    pixels = w * h
    if pixels > MAX_INFERENCE_PIXELS:
        raise ValueError(f"推理尺寸 {w}×{h} 超过 Windows {MAX_INFERENCE_PIXELS:,} 像素上限；请降低倍率或基础尺寸")
    step = config.tile - 2 * config.halo
    padded_w = w + 2 * config.halo + (-w % step)
    padded_h = h + 2 * config.halo + (-h % step)
    estimate = 120 * pixels + 12 * width * height + 3 * padded_w * padded_h + 24 * config.tile**2
    if config.stitch in ('android_blend', 'float_blend'):
        estimate += 20 * w * (step + 64)
    if estimate > MAX_ESTIMATED_BYTES:
        raise ValueError("Estimated image-processing memory exceeds 6 GiB")
    return ScalePlan(width, height, w, h, estimate)


def resize_rgb(image, width, height, interpolation):
    if image.shape[:2] == (height, width):
        return image
    import cv2
    return cv2.resize(image, (width, height), interpolation={"bicubic":cv2.INTER_CUBIC,"lanczos4":cv2.INTER_LANCZOS4}[interpolation])


def resize_mask(mask, width, height):
    if mask.shape == (height, width):
        return mask
    import cv2
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
