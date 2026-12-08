from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np


@dataclass(frozen=True)
class ErasureResult:
    image: np.ndarray
    mask: np.ndarray | None
    performance: dict | None = None
    diagnostics: dict | None = None


class Engine(Protocol):
    name: str

    def run(self, image: np.ndarray) -> ErasureResult: ...


def validate_image(image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError("Expected nonempty uint8 RGB image")


@dataclass(frozen=True)
class ColorEngine:
    colors: tuple[str, ...] = ("red", "blue")
    strength: int = 50
    dilation: int = 0
    name: str = "opencv-color"
    method: str = "combined"

    def __post_init__(self):
        if not set(self.colors) <= {"red", "blue"}:
            raise ValueError("Unsupported color")
        if self.method not in ("hsv", "rgb", "lab", "local", "combined"):
            raise ValueError("Invalid color detection method")
        if not 0 <= self.strength <= 100 or not 0 <= self.dilation <= 3:
            raise ValueError("Invalid strength or dilation")

    def detect(self, image: np.ndarray) -> np.ndarray:
        validate_image(image)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        # Strength broadens the hue and saturation ranges, not the inpaint radius.
        spread = round(7 * self.strength / 100)
        sat_min = round(145 - 100 * self.strength / 100)
        val_min = round(60 - 35 * self.strength / 100)
        eligible = (s >= sat_min) & (v >= val_min)
        selected = np.zeros(h.shape, dtype=bool)
        if "red" in self.colors:
            selected |= (h <= 5 + spread) | (h >= 175 - spread)
        if "blue" in self.colors:
            selected |= (h >= 105 - spread) & (h <= 125 + spread)
        selected &= eligible
        if self.method != "hsv":
            # Signed channel differences retain weak chroma discarded by HSV saturation.
            r, g, b = (c.astype(np.int16) for c in cv2.split(image))
            red = r - np.maximum(g, b)
            blue = b - np.maximum(r, g)
            delta = round(18 - 15 * self.strength / 100)
            rgb = np.zeros(h.shape, dtype=bool)
            lab_mask = np.zeros_like(rgb)
            local = np.zeros_like(rgb)
            if self.method in ("lab", "combined"):
                _, a, lab_b = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2LAB))
                a = a.astype(np.int16) - 128
                lab_b = lab_b.astype(np.int16) - 128
                lab_min = max(2, round(delta * 0.5))
            for color, chroma in (("red", red), ("blue", blue)):
                if color not in self.colors:
                    continue
                rgb |= chroma >= delta
                if self.method in ("lab", "combined"):
                    # Require the corresponding RGB direction to reject green/yellow.
                    axis = a if color == "red" else -lab_b
                    lab_mask |= (axis >= lab_min) & (chroma >= max(2, delta // 2))
                if self.method in ("local", "combined"):
                    height, width = chroma.shape
                    scale = min(1.0, 512 / max(height, width))
                    small = cv2.resize(chroma.astype(np.float32), (max(1, round(width * scale)),
                                       max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
                    # Estimate the positive color excess of the paper. A 5px
                    # median absorbs a 3px stroke into the background. Use a
                    # wider window on the <=512px working image; uint8 allows
                    # OpenCV median kernels larger than five.
                    positive = np.rint(np.clip(small, 0, 255)).astype(np.uint8)
                    background = cv2.medianBlur(positive, 11).astype(np.float32)
                    background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
                    local |= (chroma >= max(2, delta // 2)) & (chroma - background >= delta)
            if self.method == "rgb":
                selected = rgb
            elif self.method == "lab":
                selected = lab_mask
            elif self.method == "local":
                selected = local
            else:
                # Require local chroma contrast for the weak-color branch to reduce paper tint.
                selected |= local & (rgb | lab_mask)
            selected &= v >= val_min
        mask = selected.astype(np.uint8) * 255
        if self.dilation:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.dilation + 1,) * 2)
            mask = cv2.dilate(mask, kernel)
        return mask

    def run(self, image: np.ndarray) -> ErasureResult:
        return self.repair(image, self.detect(image))

    def repair(self, image, mask):
        if not mask.any():
            return ErasureResult(image.copy(), mask)
        if mask.all() or (self.method != "hsv" and np.count_nonzero(mask) > mask.size * 0.4):
            raise ValueError("Mask covers too much of image; reduce strength or dilation")
        # Telea estimates a local background. Do not modify any pixel outside the mask.
        repaired = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
        output = image.copy()
        output[mask != 0] = repaired[mask != 0]
        return ErasureResult(output, mask)


def run_pipeline(image: np.ndarray, engines: list[Engine], progress=None, cancel=None) -> ErasureResult:
    validate_image(image)
    current = image.copy()
    combined = np.zeros(image.shape[:2], dtype=np.uint8)
    performance = None
    diagnostics = None
    for engine in engines:
        if hasattr(engine, "run_with_progress") and (progress is not None or cancel is not None):
            result = engine.run_with_progress(current, progress, cancel=cancel)
        else:
            result = engine.run(current)
        validate_image(result.image)
        if result.image.shape != image.shape or result.mask.shape != combined.shape or result.mask.dtype != np.uint8:
            raise ValueError(f"{engine.name}: invalid result dimensions or mask")
        combined = np.maximum(combined, (result.mask != 0).astype(np.uint8) * 255)
        current = result.image
        performance = result.performance
        diagnostics = result.diagnostics
    return ErasureResult(current, combined, performance, diagnostics)


def difference_mask(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    return np.any(before != after, axis=2).astype(np.uint8) * 255
