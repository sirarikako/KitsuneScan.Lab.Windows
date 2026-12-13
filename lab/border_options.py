"""Independent edge cleanup settings (Android rc5 options and Windows opt-in)."""
from dataclasses import dataclass
from numbers import Integral, Real
import math

def rounded(v):
    return math.floor(v + .5)

@dataclass(frozen=True)
class BorderConfig:
    remove_border: bool = False
    compensate_shadow: bool = False
    strength: str = "balanced"
    search_percent: float = 2.
    dark_threshold: int = 100
    transition_pixels: int = 3
    protect_strokes: bool = True
    protect_color: bool = True
    connected: bool = True
    profile_enabled: bool = True
    adaptive_luma: bool = True
    max_gap: int = 6
    max_inset: int = 3
    smoothing_radius: int = 4
    minimum_confidence: int | None = None
    boundary_enabled: bool = True
    max_search_percent: float = 5.
    cleanup_residual: bool = True
    diagnose_noise: bool = False

    def __post_init__(self):
        if self.strength not in ("conservative","balanced","strong"):
            raise ValueError("Invalid border strength")
        for key in ("remove_border","compensate_shadow","protect_strokes","protect_color","connected",
                    "profile_enabled","adaptive_luma","boundary_enabled","cleanup_residual","diagnose_noise"):
            if type(getattr(self,key)) is not bool:
                raise ValueError("Invalid "+key)
        for key,lo,hi in (("search_percent",.5,5),("max_search_percent",2,8)):
            v=getattr(self,key)
            if isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) or not lo<=v<=hi:
                raise ValueError("Invalid "+key)
        for key,lo,hi in (("dark_threshold",30,200),("transition_pixels",1,10),
                         ("max_gap",0,16),("max_inset",0,8),("smoothing_radius",1,12),("minimum_confidence",55,95)):
            v=getattr(self,key)
            if key=="minimum_confidence" and v is None:
                continue
            if isinstance(v,bool) or not isinstance(v,Integral) or not lo<=v<=hi:
                raise ValueError("Invalid "+key)

    @property
    def enabled(self):
        return self.remove_border or self.compensate_shadow or self.diagnose_noise

    @property
    def strength_values(self):
        return {"conservative":(.08,4.,70),"balanced":(.045,3.,55),"strong":(.03,2.5,45)}[self.strength]

    def minimum_width(self,short):
        return max(3 if short<200 else 4,math.ceil(short*self.strength_values[1]/1000))

    def transition(self,short):
        return max(1,min(48,rounded(self.transition_pixels*short/1000)))

    def profile_policy(self):
        fraction,confidence,gap={"conservative":(.026,84,60),"balanced":(.017,76,50),"strong":(.012,70,42)}[self.strength]
        return fraction,self.minimum_confidence or confidence,gap

    def boundary_policy(self,short):
        window=max(9,min(40,rounded(short*.011)))
        leading=max(3,min(22,rounded(short*.008)))
        run=max(4,min(8,rounded(short/700)))
        tolerance=max(3,min(6,rounded(window*.25)))
        return (window,leading,run,tolerance,*{"conservative":(61,57,.045,78,5,2),
            "balanced":(52,35,.035,69,9,4),"strong":(48,32,.028,65,12,4)}[self.strength])
