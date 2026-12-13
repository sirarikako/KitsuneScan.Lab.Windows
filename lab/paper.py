"""Android rc5 RGB enhancement and paper state analysis v2."""
from dataclasses import dataclass
from numbers import Integral, Real
from time import perf_counter
import math
import numpy as np
from .border_options import BorderConfig


@dataclass(frozen=True)
class EnhancementConfig:
    background_edge: int = 320
    closing_kernel: int = 17
    smoothing_kernel: int = 21
    sharpen: bool = True
    minimum_sigma: float = .8
    sigma_divisor: int = 1600
    amount: float = .7
    black_clip: float = .16
    white_clip: float = .91
    gamma: float = 1.65

    def __post_init__(self):
        for name, low, high, odd in (("background_edge",160,640,False),
                ("closing_kernel",3,41,True), ("smoothing_kernel",3,51,True),
                ("sigma_divisor",800,3200,False)):
            v = getattr(self,name)
            if isinstance(v,bool) or not isinstance(v,Integral) or not low <= v <= high or odd and not v%2:
                raise ValueError("Invalid "+name)
        for name, low, high in (("minimum_sigma",.3,2),("amount",0,1.5),
                ("black_clip",0,.4),("white_clip",.7,1),("gamma",.5,3)):
            v = getattr(self,name)
            if isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) or not low <= v <= high:
                raise ValueError("Invalid "+name)
        if type(self.sharpen) is not bool:
            raise ValueError("Invalid sharpen")


@dataclass(frozen=True)
class PaperConfig:
    mode: str = "legacy"
    enhancement: EnhancementConfig = EnhancementConfig()
    android_color_guard: bool = False
    border: BorderConfig = BorderConfig()

    def __post_init__(self):
        if self.mode not in ("legacy","none","auto","color_enhancement","gaussian_binary"):
            raise ValueError("Invalid paper mode")
        if not isinstance(self.enhancement, EnhancementConfig) or type(self.android_color_guard) is not bool or not isinstance(self.border, BorderConfig):
            raise ValueError("Invalid paper config")

    @classmethod
    def from_dict(cls, value):
        if value is None:
            return cls()
        v = dict(value)
        v["enhancement"] = EnhancementConfig(**v.get("enhancement",{}))
        v["border"] = BorderConfig(**v.get("border",{}))
        return cls(**v)


THRESHOLDS = dict(analysis_max_edge=1024, grid=8, near_white=245, near_black=10,
    white_median_min=245, white_p10_min=235, white_stddev_max=6, white_range_max=15,
    white_chroma_max=6, binary_extremes_min=.98, binary_color_max=.005, binary_black_min=.015,
    binary_white_min=.35, background_coverage_min=.5, analysis_min_edge=16, tile_pixels_min=4,
    tile_percentile=.9, tile_background_min=115, tile_background_band=12, tile_paper_fraction_min=.32,
    tile_chroma_max=55, tile_chroma_stddev_max=14, shadow_luma_min=24, shadow_chroma_max=12,
    shadow_region_tiles_min=4, color_luma_min=35, color_chroma_min=24, raw_median_max=229,
    raw_p10_max=215, raw_range_min=26, raw_stddev_min=10, raw_chroma_min=13)


def percentile(hist,count,fraction):
    return int(np.searchsorted(np.cumsum(hist), math.ceil(count*fraction)))


def rank(values,fraction):
    return int(values[math.ceil(len(values)*fraction)-1]) if len(values) else None


def largest_shadow(shadows):
    remaining=set(i for i,v in enumerate(shadows) if v)
    largest=0
    while remaining:
        todo=[remaining.pop()]
        count=0
        while todo:
            i=todo.pop()
            count+=1
            for j in (i-1 if i%8 else -1,i+1 if i%8<7 else -1,i-8,i+8):
                if j in remaining:
                    remaining.remove(j)
                    todo.append(j)
        largest=max(largest,count)
    return largest


def analyze(image, check_cancel=lambda:None):
    started=perf_counter()
    h,w=image.shape[:2]
    scale=min(1.,1024/max(w,h))
    sw,sh=max(1,math.floor(w*scale+.5)),max(1,math.floor(h*scale+.5))
    xx=np.arange(sw,dtype=np.int64)
    xs=[((4*xx+pos)*w)//(4*sw) for pos in (1,3)]
    luma=np.empty((sh,sw),np.uint8)
    chroma=np.empty_like(luma)
    for y in range(sh):
        check_cancel()
        row=image[((2*y+1)*h)//(2*sh),xs[y%2]].astype(np.int32)
        luma[y]=(77*row[:,0]+150*row[:,1]+29*row[:,2]+128)>>8
        chroma[y]=row.max(axis=1)-row.min(axis=1)
    hist=np.bincount(luma.ravel(),minlength=256)
    n=sw*sh
    tiles=[]; exclusions=[]; shadows=[]; colors=[]
    ty=np.arange(sh)*8//sh
    tx=np.arange(sw)*8//sw
    for y in range(8):
        check_cancel()
        for x in range(8):
            l=luma[np.ix_(ty==y,tx==x)].ravel()
            c=chroma[np.ix_(ty==y,tx==x)].ravel()
            exclusion=None; shadow=False; candidate=0; ch=0.
            if l.size<4:
                exclusion="INSUFFICIENT_SAMPLES"
            else:
                candidate=percentile(np.bincount(l,minlength=256),l.size,.9)
                band=(l>=max(0,candidate-12))&(l<=min(255,candidate+12))
                if np.count_nonzero(band)<l.size*.32:
                    exclusion="INSUFFICIENT_PAPER"
                else:
                    values=c[band].astype(np.float64)
                    ch=float(values.mean())
                    variance=float(np.mean(values*values)-ch*ch)
                    if ch>55: exclusion="HIGH_CHROMA"
                    elif variance>196: exclusion="VARIABLE_CHROMA"
                    elif candidate<115: exclusion="LOW_LUMA"
                    shadow=exclusion=="LOW_LUMA" and candidate>=24 and ch<=12
            tiles.append(candidate if exclusion is None else None)
            exclusions.append(exclusion)
            shadows.append(shadow)
            if exclusion is None: colors.append(ch)
    valid=sorted(t for t in tiles if t is not None)
    p10,p90,median=(rank(valid,p) for p in (.1,.9,.5))
    spread=p90-p10 if valid else None
    std=float(np.std(valid)) if valid else None
    color=sorted(colors)[len(colors)//2] if colors else None
    white_count=int(hist[245:].sum())
    black_count=int(hist[:11].sum())
    white,black=white_count/n,black_count/n
    extremes=(white_count+black_count)/n
    colored=float(np.count_nonzero((luma>=35)&(chroma>=24)))/n
    coverage=len(valid)/64
    largest=largest_shadow(shadows)
    metrics={f"globalP{p}":percentile(hist,n,p/100) for p in (10,50,90,95,99)}
    metrics.update(nearWhite=white,nearBlack=black,middleGray=(n-white_count-black_count)/n,binaryExtremes=extremes,
        colored=colored,backgroundMedian=median,backgroundP10=p10,backgroundP90=p90,
        backgroundStddev=std,backgroundRange=spread,backgroundChroma=color,backgroundCoverage=coverage,
        shadowCandidateTiles=sum(shadows),largestShadowRegionTiles=largest)
    if min(sw,sh)<16 or coverage<.5:
        state,reasons="UNCERTAIN",["INSUFFICIENT_SAMPLES"]
    elif extremes>=.98 and black>=.015 and white>=.35 and colored<=.005:
        state,reasons="BINARIZED",["BINARY_EXTREMES"]
    elif median>=245 and p10>=235 and spread<=15 and std<=6 and color<=6:
        state,reasons=("UNCERTAIN",["POSSIBLE_SHADOW"]) if largest>=4 else ("WHITE_BACKGROUND",["EVEN_WHITE"])
    else:
        reasons=[]
        if median<=229: reasons.append("BACKGROUND_TOO_DARK")
        if color>=13: reasons.append("BACKGROUND_COLOR_CAST")
        if p10<=215 and spread>=26 and std>=10: reasons.append("UNEVEN_ILLUMINATION")
        state="RAW_LIKE" if reasons else "UNCERTAIN"
        reasons=reasons or ["BORDERLINE"]
    check_cancel()
    return dict(version=2,state=state,reasons=reasons,
        confidence="HIGH" if state in ("BINARIZED","WHITE_BACKGROUND") else "MODERATE" if state=="RAW_LIKE" else "LOW",
        recommended="color_enhancement" if state=="RAW_LIKE" else "none",width=sw,height=sh,
        duration_ms=int((perf_counter()-started)*1000),metrics=metrics,tiles=tiles,tile_exclusions=exclusions,
        thresholds=dict(THRESHOLDS))


def enhance_color(image, config=EnhancementConfig(), check_cancel=lambda:None):
    import cv2
    h,w=image.shape[:2]
    scale=config.background_edge/max(w,h)
    size=(max(1,math.floor(w*scale+.5)),max(1,math.floor(h*scale+.5)))
    check_cancel()
    small=cv2.resize(image,size,interpolation=cv2.INTER_AREA)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(config.closing_kernel,)*2)
    small=cv2.morphologyEx(small,cv2.MORPH_CLOSE,kernel)
    small=cv2.GaussianBlur(small,(config.smoothing_kernel,)*2,0)
    bg=np.maximum(cv2.resize(small,(w,h),interpolation=cv2.INTER_LINEAR),1)
    check_cancel()
    rgb=cv2.divide(image,bg,scale=255)
    if config.sharpen and config.amount>0:
        blurred=cv2.GaussianBlur(rgb,(0,0),max(config.minimum_sigma,max(w,h)/config.sigma_divisor))
        rgb=cv2.addWeighted(rgb,1+config.amount,blurred,-config.amount,0)
    check_cancel()
    table=np.floor(255*np.clip((np.arange(256)/255-config.black_clip)/(config.white_clip-config.black_clip),0,1)**config.gamma+.5).astype(np.uint8)
    result=cv2.LUT(rgb,table)
    check_cancel()
    return result


def prepare_paper(image, config, method, check_cancel=lambda:None):
    from dataclasses import asdict
    if config.mode=="legacy":
        return image, method, None
    analysis=analyze(image,check_cancel)
    actual=analysis["recommended"] if config.mode=="auto" else config.mode
    result=enhance_color(image,config.enhancement,check_cancel) if actual=="color_enhancement" else image
    return result, "adaptive" if actual=="gaussian_binary" else "none", dict(
        requested=asdict(config),actual=actual,analysis=analysis,changed=result is not image)


def prepare_document(image, config, method, check_cancel=lambda:None, diagnostics=True):
    """Paper enhancement -> edge cleanup, before scaling/color/binary stages."""
    from dataclasses import asdict
    prepared, actual, report = prepare_paper(image,config,method,check_cancel)
    if not config.border.enabled:
        return prepared,actual,report,{}
    from .border import clean_edges
    result, edges, images = clean_edges(image,prepared,config.border,check_cancel,diagnostics)
    if report is None:
        report=dict(requested=asdict(config),actual="legacy",analysis=analyze(image,check_cancel),changed=False)
    report["border"]=edges
    report["edgeChanged"]=result is not prepared
    report["changed"]=result is not image
    return result,actual,report,images
