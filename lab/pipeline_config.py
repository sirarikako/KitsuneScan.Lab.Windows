"""UI-independent configuration of existing local AI stages.

Keep the flat preference/worker API as an adapter. Only composition is
independent of the immutable inference snapshot.
"""
from dataclasses import asdict, dataclass
from .ai_config import TILE_SIZES, tile_halo

METHODS = ("none", "normalize", "gray", "clahe", "otsu", "adaptive", "sauvola")


@dataclass(frozen=True)
class CompositionConfig:
    threshold: float = 0.5
    mode: str = "masked"

    def __post_init__(self):
        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid threshold")
        if self.mode not in ("masked", "full"):
            raise ValueError("Unknown output mode")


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

    def __post_init__(self):
        if self.model not in ("straidr", "strnet2") or self.tile not in TILE_SIZES:
            raise ValueError("Invalid AI options")
        if self.device not in ("auto", "cpu", "gpu") or not 0 <= self.threads <= 256:
            raise ValueError("Invalid device or threads")
        if self.preset not in ("fast", "upstream") or self.stitch not in ("crop", "blend"):
            raise ValueError("Invalid inference preset or stitching")

    @property
    def halo(self):
        return tile_halo(self.tile, self.preset)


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

    @classmethod
    def from_effective_metadata(cls, parameters, max_edge):
        inference = InferenceConfig(parameters["engine"], parameters["device"],
                                    parameters["cpu_threads_requested"] or 0, parameters["tile"],
                                    parameters["preset"], parameters["stitch"])
        if parameters["halo"] != inference.halo:
            raise ValueError("Inconsistent inference halo")
        return cls(
            InputConfig(max_edge),
            ModelInputConfig(parameters["preprocessing"], parameters["window"],
                             parameters["offset"], parameters["sauvola_k"]),
            inference,
            CompositionConfig(parameters["threshold"], parameters["mode"]),
            ColorPreeraseConfig.from_legacy(parameters.get("color_preerase")),
        )

    def to_dict(self):
        value = asdict(self)
        # JSON-native representation, including derived inference options.
        if self.color_preerase is not None:
            value["color_preerase"]["colors"] = list(self.color_preerase.colors)
        value["inference"]["halo"] = self.inference.halo
        return value

    @classmethod
    def from_dict(cls, value):
        inference = dict(value["inference"])
        halo = inference.pop("halo", None)
        config = InferenceConfig(**inference)
        if halo is not None and halo != config.halo:
            raise ValueError("Inconsistent inference halo")
        return cls(InputConfig(**value["input"]), ModelInputConfig(**value["model_input"]),
                   config, CompositionConfig(**value["composition"]),
                   ColorPreeraseConfig.from_legacy(value.get("color_preerase")))

    def inference_identity(self):
        """Configuration-only identity; input/model file hashes are separate."""
        value = self.to_dict()
        del value["composition"]
        return value
