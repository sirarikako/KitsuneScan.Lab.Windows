"""Current local pipeline configuration; future algorithms extend these contracts."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class CompositionConfig:
    threshold: float = 0.5
    mode: str = "masked"

    def __post_init__(self):
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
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
    method: str
    window: int
    offset: int
    sauvola_k: float


@dataclass(frozen=True)
class InferenceConfig:
    model: str
    device: str
    threads: int
    tile: int
    halo: int
    preset: str
    stitch: str


@dataclass(frozen=True)
class PipelineConfig:
    """Effective configuration of existing local AI paths, not a UI preference."""
    input: InputConfig
    model_input: ModelInputConfig
    inference: InferenceConfig
    composition: CompositionConfig

    @classmethod
    def from_effective_metadata(cls, parameters, max_edge):
        return cls(
            InputConfig(max_edge),
            ModelInputConfig(parameters["preprocessing"], parameters["window"],
                             parameters["offset"], parameters["sauvola_k"]),
            InferenceConfig(parameters["engine"], parameters["device"],
                            parameters["cpu_threads_requested"] or 0, parameters["tile"],
                            parameters["halo"], parameters["preset"], parameters["stitch"]),
            CompositionConfig(parameters["threshold"], parameters["mode"]),
        )

    def to_dict(self):
        return asdict(self)
