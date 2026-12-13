"""Document input experiments; no AI dependency and no source mutation."""
import cv2
import numpy as np
from PIL import Image

from .pipeline_config import METHODS, ModelInputConfig


def resize_for_processing(image, max_edge=0):
    if max_edge and max(image.shape[:2]) > max_edge:
        scaled = Image.fromarray(image)
        scaled.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        return np.array(scaled)
    return image


def normalize_illumination(image):
    h, w = image.shape[:2]
    scale = min(1.0, 384 / max(h, w))
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    kernel_size = max(3, (min(gray.shape) // 12) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), max(1, kernel_size / 3))
    background = cv2.resize(background, (w, h), interpolation=cv2.INTER_LINEAR)
    gain = np.minimum(2.5, 245.0 / np.maximum(background.astype(np.float32), 32))
    return np.rint(np.clip(image.astype(np.float32) * gain[..., None], 0, 255)).astype(np.uint8)


def preprocess(image, method="none", window=51, offset=10, k=0.2, *, effective_window=None):
    ModelInputConfig(method, window, offset, k)
    if effective_window is not None:
        if not 11 <= effective_window <= 379 or effective_window % 2 != 1:
            raise ValueError("Invalid effective window")
        window = effective_window
    if method == "none":
        return image
    if method == "normalize":
        return normalize_illumination(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if method == "clahe":
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    elif method == "otsu":
        _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    elif method == "adaptive":
        gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, window, offset)
    elif method == "sauvola":
        # Integral-like box filters, float32 to limit memory at camera resolutions.
        g = gray.astype(np.float32)
        mean = cv2.boxFilter(g, -1, (window, window), borderType=cv2.BORDER_REPLICATE)
        squared = cv2.sqrBoxFilter(g, cv2.CV_32F, (window, window), borderType=cv2.BORDER_REPLICATE)
        std = np.sqrt(np.maximum(squared - mean * mean, 0))
        gray = np.where(g > mean * (1 + k * (std / 128 - 1)), 255, 0).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
