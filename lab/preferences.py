"""Local UI preferences only; never store credentials, consent or document paths."""
import json
import math
import os
import tempfile
import threading
from copy import deepcopy
from pathlib import Path

from .preprocess import METHODS
from .pipeline_config import CompositionConfig
from .border_options import BorderConfig
from .artifact_contract import BORDER_DIAGNOSTICS
from dataclasses import asdict

BORDER_DEFAULTS = {f'border_{k}': (0 if v is None else v) for k,v in asdict(BorderConfig()).items()}

ADVANCED_DEFAULTS = {"hard_erase_threshold": 0.8, "expansion_mode": "none",
                     "dilation_radius": 0, "expansion_target": "replacement_only", "base": "legacy",
                     "connected_seed_threshold": .8, "connected_candidate_threshold": .1,
                     "connected_max_distance": 4, "connected_restrict_near_original_ink": True,
                     "residual_enabled": False, "residual_min_candidate_score": .15,
                     "residual_max_neighbor_distance": 2, "residual_max_component_area": 400,
                     "residual_min_score_pixel_ratio": .35,
                     "noise_enabled": False, "noise_max_area": 16, "noise_min_score_evidence": .15,
                     "noise_require_near_ai_erased": True, "noise_max_neighbor_distance": 4}


def advanced_value(value):
    if not isinstance(value, dict) or not set(value) <= set(ADVANCED_DEFAULTS):
        return dict(ADVANCED_DEFAULTS)
    candidate = {**ADVANCED_DEFAULTS, **value}
    try:
        CompositionConfig(**candidate)
    except (TypeError, ValueError):
        return dict(ADVANCED_DEFAULTS)
    return candidate


DEFAULTS = {
    "engine_name": "straidr", "max_edge": 0, "use_color": False,
    "colors": ["red", "blue"], "color_method": "combined",
    "strength": 50, "dilation": 0, "methods": "none",
    "experiment_methods": ["none"], "window": 51, "offset": 10, "k": 0.2,
    "tile": 512, "preset": "fast", "stitch": "blend",
    "inference_scale": "1", "inference_interpolation": "bicubic", "inference_scale_window": False,
    "halo_override": 0, "mirror": "preset", "padding": "preset", "device": "auto",
    "threads": 0, "cloud_edges": False, "cloud_orient": False,
    "batch_mode": "full", "batch_threshold": 0.5, "batch_advanced": ADVANCED_DEFAULTS,
    "paper_mode": "legacy", "android_color_guard": False,
    "background_edge": 320, "closing_kernel": 17, "smoothing_kernel": 21, "sharpen": True,
    "minimum_sigma": .8, "sigma_divisor": 1600, "amount": .7, "black_clip": .16, "white_clip": .91, "gamma": 1.65,
    **BORDER_DEFAULTS,
    "reference": "model_input", "comparison_mode": "side", "kind": "mask",
}

_CHOICES = {
    "engine_name": ("straidr", "strnet2", "opencv", "baidu-v2"),
    "max_edge": (0, 2400, 1600, 1200),
    "color_method": ("combined", "hsv", "rgb", "lab", "local"),
    "methods": METHODS,
    "paper_mode": ("legacy","none","auto","color_enhancement","gaussian_binary"),
    "border_strength": ("conservative","balanced","strong"),
    "border_minimum_confidence": (0,*range(55,96)),
    "tile": (256, 512, 768, 1024),
    "preset": ("fast", "upstream"), "stitch": ("blend", "crop", "android_blend", "float_blend"),
    "inference_scale": ("1", "1.5", "2", "2.5"), "inference_interpolation": ("bicubic", "lanczos4"),
    "halo_override": (0, 64, 96, 106, 128, 192), "mirror": ("preset", "none", "horizontal_flip"),
    "padding": ("preset", "edge", "reflect"),
    "device": ("auto", "cpu", "gpu"),
    "threads": (0, 1, 2, 4, 6, 8, 12, 16, 20),
    "batch_mode": ("full", "masked", "hard_erase", "hybrid"),
    "reference": ("model_input", "original", "ai_raw"),
    "comparison_mode": ("side", "wipe"),
    "kind": ("mask", "changed", "score", "ai_raw", "model_input",
             "color_mask", "color_result", "ai_mask", "api_input", "inference_original", "combined_inference_mask", "paper_preprocessed", "paper_inference",
             "ai_threshold_mask", "ai_replacement_mask", "ai_hard_erase_mask", "ai_expanded_mask",
             "actual_erased_mask", "added_ink_mask", "composed_inference", "residual_cleanup_mask", "noise_cleanup_mask", *BORDER_DIAGNOSTICS),
}
_RANGES = {
    "strength": (0, 100, 1), "dilation": (0, 3, 1),
    "window": (11, 151, 2), "offset": (0, 30, 1),
    "border_search_percent": (.5,5,.1), "border_max_search_percent": (2,8,.1),
    "border_dark_threshold": (30,200,1), "border_transition_pixels": (1,10,1),
    "border_max_gap": (0,16,1), "border_max_inset": (0,8,1), "border_smoothing_radius": (1,12,1),
    "background_edge": (160,640,1), "closing_kernel": (3,41,2), "smoothing_kernel": (3,51,2),
    "minimum_sigma": (.3,2,.01), "sigma_divisor": (800,3200,1), "amount": (0,1.5,.01),
    "black_clip": (0,.4,.01), "white_clip": (.7,1,.01), "gamma": (.5,3,.01),
    "k": (0, 0.5, 0.05), "batch_threshold": (0, 1, 0.05),
}
_LISTS = {"colors": ("red", "blue"), "experiment_methods": METHODS}
_LOCK = threading.RLock()


def valid_value(key, value):
    """Return a canonical valid value or the factory default for this field."""
    if key == "batch_advanced":
        return advanced_value(value)
    default = DEFAULTS[key]
    if type(default) is bool:
        return value if type(value) is bool else default
    if key in _LISTS:
        allowed = _LISTS[key]
        if not isinstance(value, list) or any(type(v) is not str or v not in allowed for v in value):
            return deepcopy(default)
        # Empty colors cannot run; an empty experiment selection means explicit none.
        return [v for v in allowed if v in value] or deepcopy(default)
    if key in _CHOICES:
        if isinstance(default, int):
            if type(value) not in (int, float) or value not in _CHOICES[key]:
                return default
            return int(value)
        return value if type(value) is str and value in _CHOICES[key] else default
    low, high, step = _RANGES[key]
    if type(value) not in (int, float):
        return default
    # Bounds first: avoid float overflow from pathological JSON integers.
    if not low <= value <= high or not math.isfinite(value):
        return default
    n = round((value - low) / step)
    canonical = low + n * step
    if not math.isclose(value, canonical, abs_tol=1e-8, rel_tol=0):
        return default
    return int(canonical) if isinstance(default, int) else round(canonical, 8)


def sanitize(values):
    if not isinstance(values, dict):
        values = {}
    result = {key: valid_value(key, values.get(key)) for key in DEFAULTS}
    try:
        CompositionConfig(result["batch_threshold"], result["batch_mode"], **result["batch_advanced"])
    except ValueError:
        # Preserve the user's independent controls; invalid persisted HYBRID
        # must not execute until a valid threshold pair is explicitly selected.
        result["batch_mode"] = "full"
    return result


class LabPreferences:
    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        with _LOCK:
            try:
                return sanitize(json.loads(self.path.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError, RecursionError):
                return deepcopy(DEFAULTS)

    def _write(self, values):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                             dir=self.path.parent, prefix=".lab-preferences-",
                                             suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(sanitize(values), stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def update(self, changes):
        # Read/merge/write under one lock so independent UI events cannot lose fields.
        with _LOCK:
            values = self.load()
            values.update({key: valid_value(key, value) for key, value in changes.items() if key in DEFAULTS})
            values = sanitize(values)
            self._write(values)
            return values

    def reset(self):
        with _LOCK:
            values = deepcopy(DEFAULTS)
            self._write(values)
            return values
