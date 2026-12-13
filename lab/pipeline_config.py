"""UI-independent configuration of existing local AI stages.

Keep the flat preference/worker API as an adapter. Only composition is
independent of the immutable inference snapshot.
"""
from dataclasses import asdict, dataclass
import math
from numbers import Real, Integral
from .ai_config import TILE_SIZES, tile_halo
from .paper import PaperConfig
from .border_options import BorderConfig

METHODS = ("none", "normalize", "gray", "clahe", "otsu", "adaptive", "sauvola")


@dataclass(frozen=True)
class CompositionConfig:
    threshold: float = 0.5
    mode: str = "masked"

    hard_erase_threshold: float = 0.8
    expansion_mode: str = "none"
    dilation_radius: int = 0
    expansion_target: str = "replacement_only"
    base: str = "legacy"
    connected_seed_threshold: float = 0.8
    connected_candidate_threshold: float = 0.1
    connected_max_distance: int = 4
    connected_restrict_near_original_ink: bool = True
    residual_enabled: bool = False
    residual_min_candidate_score: float = 0.15
    residual_max_neighbor_distance: int = 2
    residual_max_component_area: int = 400
    residual_min_score_pixel_ratio: float = 0.35
    noise_enabled: bool = False
    noise_max_area: int = 16
    noise_min_score_evidence: float = 0.15
    noise_require_near_ai_erased: bool = True
    noise_max_neighbor_distance: int = 4

    def __post_init__(self):
        for name in ("threshold", "hard_erase_threshold", "connected_seed_threshold",
                     "connected_candidate_threshold", "residual_min_candidate_score",
                     "residual_min_score_pixel_ratio", "noise_min_score_evidence"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not 0 <= value <= 1 or not math.isfinite(value)):
                raise ValueError(f"Invalid {name}")
        if self.mode not in ("masked", "full", "hard_erase", "hybrid"):
            raise ValueError("Unknown output mode")
        if self.mode == "hybrid" and self.threshold > self.hard_erase_threshold:
            raise ValueError("Hybrid thresholds out of order")
        if self.expansion_mode not in ("none", "morphological", "hysteresis_connected"):
            raise ValueError("Unknown expansion mode")
        if (isinstance(self.dilation_radius, bool) or not isinstance(self.dilation_radius, Integral)
                or not 0 <= self.dilation_radius <= 8):
            raise ValueError("Invalid dilation radius")
        if self.expansion_target not in ("replacement_only", "hard_erase_only", "both"):
            raise ValueError("Unknown expansion target")
        if self.base not in ("legacy", "model_input"):
            raise ValueError("Unknown composition base")
        if (self.expansion_mode == "hysteresis_connected"
                and self.connected_candidate_threshold > self.connected_seed_threshold):
            raise ValueError("Connected thresholds out of order")
        for name in ("connected_restrict_near_original_ink", "residual_enabled",
                     "noise_enabled", "noise_require_near_ai_erased"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"Invalid {name}")
        for name, maximum in (("connected_max_distance", 12),
                              ("residual_max_neighbor_distance", 12),
                              ("residual_max_component_area", 5000),
                              ("noise_max_area", 200), ("noise_max_neighbor_distance", 12)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= maximum:
                raise ValueError(f"Invalid {name}")

    @property
    def effective_radius(self):
        return int(self.dilation_radius) if self.mode != "full" and self.expansion_mode == "morphological" else 0

    @property
    def effective_connected_distance(self):
        return int(self.connected_max_distance) if self.mode != "full" and self.expansion_mode == "hysteresis_connected" else 0

    @property
    def has_expansion(self):
        return bool(self.effective_radius or self.effective_connected_distance)

    @property
    def has_spatial(self):
        return self.has_expansion or self.residual_enabled or self.noise_enabled

    @classmethod
    def from_parameters(cls, parameters):
        options = parameters.get("composition")
        if options is None:
            return cls(parameters["threshold"], parameters["mode"])
        policy = cls(**options)
        if policy.threshold != parameters["threshold"] or policy.mode != parameters["mode"]:
            raise ValueError("Inconsistent composition parameters")
        return policy


@dataclass(frozen=True)
class InputConfig:
    max_edge: int = 0

    def __post_init__(self):
        if self.max_edge not in (0, 1200, 1600, 2400):
            raise ValueError("Invalid processing resolution")


@dataclass(frozen=True)
class ModelInputConfig:
    method: str = "none"
    window: int = 51
    offset: int = 10
    sauvola_k: float = 0.2

    def __post_init__(self):
        if (self.method not in METHODS or not 11 <= self.window <= 151
                or self.window % 2 == 0 or not 0 <= self.offset <= 30
                or not 0 <= self.sauvola_k <= 0.5):
            raise ValueError("Invalid preprocessing options")


@dataclass(frozen=True)
class InferenceConfig:
    model: str = "straidr"
    device: str = "cpu"
    threads: int = 0
    tile: int = 512
    preset: str = "fast"
    stitch: str = "blend"
    scale: float = 1.0
    interpolation: str = "bicubic"
    scale_window: bool = False
    halo_override: int | None = None
    mirror: str = "preset"
    padding: str = "preset"

    def __post_init__(self):
        if self.model not in ("straidr", "strnet2") or self.tile not in TILE_SIZES:
            raise ValueError("Invalid AI options")
        if self.device not in ("auto", "cpu", "gpu") or not 0 <= self.threads <= 256:
            raise ValueError("Invalid device or threads")
        if self.preset not in ("fast", "upstream") or self.stitch not in ("crop", "blend", "android_blend", "float_blend"):
            raise ValueError("Invalid inference preset or stitching")

        if isinstance(self.scale, bool) or not isinstance(self.scale, Real) or self.scale not in (1, 1.5, 2, 2.5):
            raise ValueError("Invalid inference scale")
        if self.interpolation not in ("bicubic", "lanczos4") or type(self.scale_window) is not bool:
            raise ValueError("Invalid interpolation or window scaling")
        if self.halo_override is not None and (isinstance(self.halo_override, bool)
                or not isinstance(self.halo_override, Integral)
                or self.halo_override not in (64, 96, 106, 128, 192)):
            raise ValueError("Invalid halo override")
        if not 32 <= self.halo < self.tile / 2:
            raise ValueError("Halo is incompatible with tile size")
        if self.mirror not in ("preset", "none", "horizontal_flip") or self.padding not in ("preset", "edge", "reflect"):
            raise ValueError("Invalid mirror or padding")
        object.__setattr__(self, "scale", float(self.scale))

    @property
    def halo(self):
        return tile_halo(self.tile, self.preset) if self.halo_override is None else int(self.halo_override)

    @property
    def effective_mirror(self):
        return "horizontal_flip" if self.mirror == "horizontal_flip" or self.mirror == "preset" and self.preset == "upstream" else "none"

    @property
    def effective_padding(self):
        return ("reflect" if self.preset == "upstream" else "edge") if self.padding == "preset" else self.padding

    def options(self):
        return {name: getattr(self, name) for name in
                ("scale", "interpolation", "scale_window", "halo_override", "mirror", "padding")}


@dataclass(frozen=True)
class ColorPreeraseConfig:
    colors: tuple[str, ...] = ("red", "blue")
    strength: int = 50
    dilation: int = 0
    method: str = "combined"

    def __post_init__(self):
        object.__setattr__(self, "colors", tuple(self.colors))
        if not set(self.colors) <= {"red", "blue"}:
            raise ValueError("Unsupported color")
        if self.method not in ("hsv", "rgb", "lab", "local", "combined"):
            raise ValueError("Invalid color detection method")
        if not 0 <= self.strength <= 100 or not 0 <= self.dilation <= 3:
            raise ValueError("Invalid strength or dilation")

    @classmethod
    def from_legacy(cls, value):
        if value is None:
            return None
        return cls(value["colors"], value["strength"], value["dilation"], value["method"])


@dataclass(frozen=True)
class PipelineConfig:
    """Requested or resolved local AI options; never contains credentials."""
    input: InputConfig
    model_input: ModelInputConfig
    inference: InferenceConfig
    composition: CompositionConfig
    color_preerase: ColorPreeraseConfig | None = None
    paper: PaperConfig = PaperConfig()

    @classmethod
    def from_effective_metadata(cls, parameters, max_edge):
        inference = InferenceConfig(parameters["engine"], parameters["device"],
                                    parameters["cpu_threads_requested"] or 0, parameters["tile"],
                                    parameters["preset"], parameters["stitch"], **parameters.get("inference_options", {}))
        if (parameters["halo"] != inference.halo
                or parameters.get("effective_mirror", inference.effective_mirror) != inference.effective_mirror
                or parameters.get("effective_padding", inference.effective_padding) != inference.effective_padding):
            raise ValueError("Inconsistent effective inference options")
        return cls(
            InputConfig(max_edge),
            ModelInputConfig(parameters["preprocessing"], parameters["window"],
                             parameters["offset"], parameters["sauvola_k"]),
            inference,
            CompositionConfig.from_parameters(parameters),
            ColorPreeraseConfig.from_legacy(parameters.get("color_preerase")),
            PaperConfig.from_dict(parameters.get("paper")),
        )

    def to_dict(self):
        value = asdict(self)
        # JSON-native representation, including derived inference options.
        if self.color_preerase is not None:
            value["color_preerase"]["colors"] = list(self.color_preerase.colors)
        # Preserve default identities of historical snapshots.
        if self.paper == PaperConfig():
            value.pop("paper")
        elif self.paper.border == BorderConfig():
            value["paper"].pop("border")
        value["schema_version"] = 2
        value["inference"]["halo"] = self.inference.halo
        value["inference"]["effective_mirror"] = self.inference.effective_mirror
        value["inference"]["effective_padding"] = self.inference.effective_padding
        return value

    @classmethod
    def from_dict(cls, value):
        if value.get("schema_version", 1) not in (1, 2):
            raise ValueError("Unsupported pipeline configuration schema")
        inference = dict(value["inference"])
        halo = inference.pop("halo", None)
        mirror = inference.pop("effective_mirror", None)
        padding = inference.pop("effective_padding", None)
        config = InferenceConfig(**inference)
        if (halo is not None and halo != config.halo
                or mirror is not None and mirror != config.effective_mirror
                or padding is not None and padding != config.effective_padding):
            raise ValueError("Inconsistent effective inference options")
        return cls(InputConfig(**value["input"]), ModelInputConfig(**value["model_input"]),
                   config, CompositionConfig(**value["composition"]),
                   ColorPreeraseConfig.from_legacy(value.get("color_preerase")), PaperConfig.from_dict(value.get("paper")))

    def inference_identity(self):
        """Configuration-only identity; input/model file hashes are separate."""
        value = self.to_dict()
        del value["composition"]
        return value

    def matches_inference_identity(self, recorded):
        if recorded == self.inference_identity():
            return True
        if not isinstance(recorded, dict) or "composition" in recorded or recorded.get("schema_version", 1) != 1:
            return False
        try:
            previous = PipelineConfig.from_dict({**recorded, "composition": asdict(self.composition)})
        except (TypeError, ValueError, KeyError):
            return False
        return previous.inference_identity() == self.inference_identity()
