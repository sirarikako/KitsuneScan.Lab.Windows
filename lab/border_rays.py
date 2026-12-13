"""Edge-normal classifiers ported from rc5 BorderProfile and PaperBoundaryDetector.

All arrays here are tangent x depth; no whole-page connected component labeling.
"""
from dataclasses import dataclass, replace
from collections import Counter
import math
import numpy as np
from .border_options import rounded

OUTSIDE, RESIDUAL, INK, NOISE, PAGE, CORNER = 1,2,4,8,16,32

def luma(rgb):
    rgb=np.asarray(rgb,dtype=np.int32)
    return (77*rgb[...,0]+150*rgb[...,1]+29*rgb[...,2]+128)>>8

def chroma(rgb):
    return np.max(rgb,axis=-1)-np.min(rgb,axis=-1)

def cast(a,b):
    return chroma(np.asarray(a,dtype=np.int32)-np.asarray(b,dtype=np.int32))

def warm(rgb):
    p=rgb.astype(np.int32)
    r,g,b=np.moveaxis(p,-1,0)
    return (r-g>=6)&(r-g<=36)&(g-b>=5)&(g-b<=34)&(r-b<=65)

def distinct_ink(pixel,reference,protect):
    p=np.asarray(pixel,dtype=np.int32)
    ref=np.asarray(reference,dtype=np.int32)
    rg=p[...,0]-p[...,1];gb=p[...,1]-p[...,2]
    pr=ref[...,0]-ref[...,1];pg=ref[...,1]-ref[...,2]
    t=23 if protect else 31
    return ((rg>=t)&(rg-gb-pr+pg>=t+11)&(rg>=gb+14))|((-gb>=t)&(-gb-rg>t)&(pg-gb>t))

def smooth(v):
    v=np.clip(v,0,1)
    return v*v*(3-2*v)

def prefix(mask):
    return np.cumprod(mask,axis=1,dtype=np.uint8).sum(axis=1,dtype=np.int32)

def groups(indices, link):
    start=0
    while start<len(indices):
        end=start+1
        while end<len(indices) and link(indices[end-1],indices[end]):
            end+=1
        yield indices[start:end]
        start=end

def connected(raw,depth,probe,paper,opts,short,threshold,check):
    n=raw.shape[0]
    levels=luma(raw)
    lengths=prefix(levels[:,:depth]<=threshold)
    flat=np.ones(n,bool);color=np.zeros(n,bool);unsupported=np.zeros(n,bool)
    stride=max(2,opts.transition(short))
    for t in np.flatnonzero(lengths):
        if t%64==0:check()
        d=int(lengths[t])
        band=levels[t,:d]
        flat[t]=band.max()-band.min() <= (45 if opts.protect_strokes else 55)
        color[t]=np.any(chroma(raw[t,:d]) >= (24 if opts.protect_color else 42))
        unsupported[t]=min(levels[t,min(d+stride-1,probe-1)],levels[t,min(d+2*stride-1,probe-1)])<max(145,paper-48)
    accepted=np.zeros(n,bool);veto=np.zeros(n,bool);hard=np.zeros(n,bool)
    rejects=Counter()
    width=opts.minimum_width(short)
    contact=max(10,math.ceil(n*opts.strength_values[0]))
    nearby=max(2,rounded(short/350))
    buffer=max(1,nearby//2) if opts.protect_strokes else 0
    for group in groups(np.flatnonzero(lengths),lambda a,b:b==a+1):
        check()
        start,end=int(group[0]),int(group[-1])+1
        solid=np.count_nonzero((lengths[group]>=width)&flat[group]&~unsupported[group]&~color[group])
        if len(group)<contact or solid<contact*3//4 or solid*100<len(group)*28:
            hard[group]=color[group]
            veto[group]=color[group]|(lengths[group]<width)
            for t in group:
                rejects["COLORED_CONTENT" if color[t] else "INSUFFICIENT_WIDTH" if lengths[t]<width else "WEAK_TRANSITION" if unsupported[t] else "INSUFFICIENT_CONTACT"]+=1
            continue
        for t in group:
            branch=lengths[t]-max(lengths[max(start,t-nearby)],lengths[min(end-1,t+nearby)])>=max(2,nearby)
            bad=color[t] or not flat[t] or branch
            if bad:
                hard[max(start,t-buffer):min(end,t+buffer+1)]=True
                veto[max(start,t-buffer):min(end,t+buffer+1)]=True
            accepted[t]=lengths[t]>=width and not unsupported[t] and not bad
        accepted[group]&=~veto[group]
        for t in group[~accepted[group]]:
            rejects["COLORED_CONTENT" if color[t] else "TEXTURE_OR_BRANCH" if hard[t] else "INSUFFICIENT_WIDTH" if lengths[t]<width else "WEAK_TRANSITION"]+=1
    def core(reverse):
        limit=min(n,max(contact,rounded(short*opts.search_percent/50)))
        consecutive=0;minimum=10**9
        for i in range(limit):
            t=n-1-i if reverse else i
            if not accepted[t]:
                if veto[t]:return 0
                consecutive=0;minimum=10**9
            else:
                minimum=min(minimum,int(lengths[t]));consecutive+=1
                if consecutive>=nearby*2:return minimum
        return 0
    return dict(length=lengths,accepted=accepted,veto=veto,hard=hard,color=color,
                first_core=core(False),last_core=core(True),rejections=dict(rejects))

@dataclass(frozen=True)
class ProfileRay:
    start:int
    end:int
    raw_level:int
    level:int
    color:tuple
    contrast:int
    exterior:bool
    brown:bool
    rejection:str|None=None
    confidence:int=0
    accepted:bool=False
    @property
    def width(self):return self.end-self.start

def profiles(raw,cur,depth,probe,raw_paper,paper,opts,short,check):
    n=raw.shape[0];rl=luma(raw);cl=luma(cur)
    rc=chroma(raw);cc=chroma(cur)
    fraction,confidence,gap=opts.profile_policy()
    cutoff=min(max(opts.dark_threshold,166) if opts.adaptive_luma else opts.dark_threshold,paper[0]-gap)
    color_limit=24 if opts.protect_color else 42
    rays=[None]*n
    for t in range(n):
        if t%64==0:check()
        hit=np.flatnonzero(cl[t,:min(depth,opts.max_inset+1)]<=cutoff)
        if not hit.size:continue
        start=int(hit[0])
        stop=np.flatnonzero(cl[t,start:depth]>cutoff)
        d=start+int(stop[0]) if stop.size else depth
        band=cl[t,start:d]
        raw_level=int(rl[t,start:d].sum()//(d-start));level=int(band.sum()//(d-start))
        raw_inner=raw[t,min(d,probe-1)];inner=cur[t,min(d,probe-1)]
        raw_diff=int(luma(raw_inner))-raw_level;contrast=int(luma(inner))-level
        colored=(rc[t,start:d]>=color_limit)|(cc[t,start:d]>=color_limit)
        brown=warm(raw[t,start:d])&((cc[t,start:d]<color_limit)|warm(cur[t,start:d]))
        ink=bool(np.any(colored&~brown))
        brown=bool(np.any(colored&brown))
        inner_raw=raw[t,d:min(probe,d+4)];inner_cur=cur[t,d:min(probe,d+4)]
        hits=np.count_nonzero((luma(inner_cur)>=paper[0]-33)&(cast(inner_cur,paper[1])<=27)&
                              (luma(inner_raw)>=raw_paper[0]-46)&(cast(inner_raw,raw_paper[1])<=30))
        exterior=start==0 or bool(np.any((rl[t,:start]<int(luma(raw_inner))-13)|(cast(raw[t,:start],raw_inner)>17)))
        reason=("COLORED_CONTENT" if ink else "TEXTURE_OR_BRANCH" if band.max()-band.min()>(43 if opts.protect_strokes else 55)
                else "WEAK_TRANSITION" if d>=probe or hits<3 or luma(inner)<paper[0]-36
                else "LOW_CONTRAST" if raw_diff<21 or contrast<gap else None)
        rays[t]=ProfileRay(start,d,raw_level,level,tuple(map(int,raw[t,start])),contrast,exterior,brown,reason)
    valid=[i for i,r in enumerate(rays) if r is not None and r.rejection is None]
    minimum=max(12,math.ceil(n*fraction))
    result=rays.copy()
    def link(a,b):
        l,r=rays[a],rays[b]
        return b-a<=opts.max_gap+1 and abs(l.end-r.end)<=max(2,min(8,b-a+2)) and abs(l.raw_level-r.raw_level)<=32 and cast(l.color,r.color)<=29
    for positions in groups(valid,link):
        check()
        g=[rays[t] for t in positions];extent=positions[-1]-positions[0]+1
        direct=sum(r.start==0 for r in g);exterior=sum(r.exterior for r in g);brown=sum(r.brown for r in g)
        lo=min(r.width for r in g);hi=max(r.width for r in g)
        varied=hi-lo>=2 and sum(r.width>lo for r in g)>=max(4,minimum//3) and sum(r.width<hi for r in g)>=max(4,minimum//3)
        substantial=sum(r.width>=max(5,opts.minimum_width(short)) for r in g)>=max(4,minimum//3)
        inset=sum(r.start>0 and r.exterior for r in g)>=max(6,minimum//2)
        physical=varied or substantial or inset
        supported=len(g)>=minimum and len(g)*100>=extent*63 and (direct>0 or inset) and physical
        radius=opts.smoothing_radius
        for i,t in enumerate(positions):
            if i%64==0:check()
            r=g[i];older=g[max(0,i-radius)];newer=g[min(len(g)-1,i+radius)]
            expected=r.end if older is newer else (older.end+newer.end+1)//2
            branch=r.end>max(older.end,newer.end)+2 or r.end-expected>3
            near=r.exterior or any(g[j].exterior and abs(positions[j]-t)<=radius*3 for j in range(max(0,i-2*radius),min(len(g),i+2*radius+1)))
            reliable_brown=not r.brown or exterior*100>=len(g)*80 and brown*100>=len(g)*85 and (substantial or inset)
            ink=opts.protect_strokes and any(q is not None and (q.rejection=="COLORED_CONTENT" or q.rejection=="WEAK_TRANSITION" and q.end>r.end+2) for q in rays[max(0,t-1):min(n,t+2)])
            conf=max(0,min(100,52+min(20,r.contrast//5)+(12 if physical else 0)+(9 if near else 0)+min(7,7*len(g)//max(1,2*minimum))-min(12,abs(r.end-expected)*2)))
            reason="TEXTURE_OR_BRANCH" if branch or ink else "COLORED_CONTENT" if not reliable_brown else "INSUFFICIENT_SUPPORT" if not supported or not near else "LOW_CONFIDENCE" if conf<confidence else None
            result[t]=replace(r,rejection=reason,confidence=conf,accepted=reason is None)
    return result

@dataclass(frozen=True)
class PaperRay:
    first:int
    end:int
    contrast:int
    cast:int
    peak:bool
    outer_luma:int
    ink:bool
    sharp:bool

def gradual(levels):
    if len(levels)<2:return False
    deficit=int(levels[-1]-levels[0])
    if deficit<16:return False
    delta=np.diff(levels)
    return np.count_nonzero(delta>2)>=3 and -delta[delta<0].sum()<=max(5,deficit//10) and delta.max()<=max(12,deficit*38//100)

def boundary(raw,cur,depth,legacy_depth,probe,raw_paper,paper,white,opts,short,check):
    n=raw.shape[0]
    window,leading,run,tol,support,contact,minfrac,minconf,bridge,residual=opts.boundary_policy(short)
    observations=[None]*n;inward=np.full(n,-1,np.int32);confidence=np.zeros(n,np.int32)
    accepted=np.zeros(n,np.int32);observed=np.zeros(n,np.int32);flags=np.zeros((n,depth),np.uint8)
    rejects=Counter()
    rl=luma(raw);cl=luma(cur)
    bright=248 if white else paper[0]-9;dark=244 if white else paper[0]-15
    ispaper=(cl>=bright)&((cur.min(axis=2)>=233) if white else (cast(cur,paper[1])<=15))
    horizon=min(depth,leading)
    for t in range(n):
        if t%48==0:check()
        hits=np.flatnonzero(cl[t,:horizon]<dark)
        if not hits.size:continue
        initial=int(hits[0]);early=initial>=run and bool(ispaper[t,:run].all())
        count=0
        for d in range(initial+1,probe):
            count=count+1 if ispaper[t,d] else 0
            if count<run:continue
            end=d-run+1
            if end>depth:break
            raw_inner=raw[t,end:min(end+run+2,probe)].sum(axis=0,dtype=np.int32)//min(run+2,probe-end)
            if cast(raw_inner,raw_paper[1])>36:
                rejects["paper_cast_mismatch"]+=1;break
            recent=max(initial,end-5)
            recent_pixel=raw[t,recent:end].sum(axis=0,dtype=np.int32)//(end-recent)
            outside=raw[t,initial:end].sum(axis=0,dtype=np.int32)//(end-initial)
            outer=int(luma(outside));inner=int(luma(raw_inner));recent_l=int(luma(recent_pixel))
            contrast=inner-min(recent_l,outer)
            color=int(max(cast(raw_inner,recent_pixel),cast(raw_inner,outside)))
            if contrast<9 and color<15 or early and contrast<17 and color<20 or end>legacy_depth and contrast<14 and color<18:
                rejects["weak_original_transition"]+=1;break
            sharp=inner-recent_l>=15 or color>=16
            for k in range(initial+2,end-1):
                if sharp:break
                a=raw[t,k-2:k].sum(axis=0,dtype=np.int32)//2
                b=raw[t,k:k+2].sum(axis=0,dtype=np.int32)//2
                sharp=luma(b)-luma(a)>=16 or cast(a,b)>=18
            if sharp and color<16 and gradual(rl[t,initial:end+1]):sharp=False
            if not sharp:rejects["gradual_light_transition"]+=1
            ink=bool(np.any(distinct_ink(raw[t,initial:end],raw_inner,opts.protect_color)))
            observations[t]=PaperRay(initial,end,contrast,color,inner-recent_l>=18 or color>=22,outer,ink,bool(sharp))
            observed[t]=end
            break
        if observations[t] is None:rejects["no_supported_paper_step"]+=1
    positions=[]
    for t,r in enumerate(observations):
        if t%64==0:check()
        if r is None:continue
        start=max(0,t-window);stop=min(n,t+window+1)
        nearby=sorted(q.end for q in observations[start:stop] if q is not None and not q.ink)
        count=len(nearby)
        if count*100<(stop-start)*support or count<4:
            rejects["weak_local_support"]+=1;continue
        difference=r.end-nearby[count//2]
        flank=3 if opts.protect_strokes else 2
        left=observations[t-flank] if t>=flank else None
        right=observations[t+flank] if t+flank<n else None
        if left and right and abs(left.end-right.end)<=2 and r.end>max(left.end,right.end)+2:
            inward[t]=max(left.end,right.end);rejects["local_ink_projection"]+=1;continue
        tolerance=tol+(2 if (t<window or t>=n-window) and r.peak and r.contrast>=20 else 0)
        if r.ink or abs(difference)>tolerance:
            rejects["chromatic_ink" if r.ink else "inward_projection_or_unstable_width"]+=1;continue
        confidence[t]=max(1,min(100,47+min(20,r.contrast//3)+min(12,r.cast//3)+(6 if r.peak else 0)+count*15//(stop-start)-2*abs(difference)+(8 if r.first<=1 else 0)))
        positions.append(t)
    for track in groups(positions,lambda a,b:b-a<=bridge+1):
        check()
        rays=[observations[t] for t in track];widths=sorted(r.end-r.first for r in rays);m=len(rays)
        low,high=widths[(m-1)//10],widths[(m-1)*9//10]
        strong=sum(r.sharp for r in rays);contacts=sum(r.first<=1 for r in rays)*100//m
        color=sorted(r.cast for r in rays)[m//2];contrast=sorted(r.contrast for r in rays)[m//2]
        substantial=widths[m//2]>=6 and sum(r.outer_luma>=105 for r in rays)*2>=m
        solid=low>=max(7,rounded(short*.008)) and contacts>=80 and contrast>=35 and m*5>=n
        shape=high-low>=1 or color>=17 and high>=2 or substantial or solid
        required=max(16,rounded(n*minfrac))
        could_ink=color<13 and contrast>=35 and m*100<n*13 and widths[m//2]<13
        reliable=not could_ink and strong*2>=m and m>=required and m*100>=(track[-1]-track[0]+1)*support and (contacts>=contact or color>=17 and contrast>=14) and shape
        for i,t in enumerate(track):
            r=rays[i]
            if not reliable or confidence[t]<minconf:
                rejects["low_confidence" if reliable else "weak_track_or_printed_rule"]+=1;continue
            if not r.sharp:
                radius=window*5
                before=next((j for j in range(i-1,max(-1,i-radius-1),-1) if rays[j].sharp),None)
                after=next((j for j in range(i+1,min(m,i+radius+1)) if rays[j].sharp),None)
                if before is None or after is None or t-track[before]>radius or track[after]-t>radius or abs(r.end-rays[before].end)>2*tol or abs(r.end-rays[after].end)>2*tol or abs(r.outer_luma-rays[before].outer_luma)>26 or abs(r.outer_luma-rays[after].outer_luma)>26:
                    rejects["unanchored_soft_step"]+=1;continue
            accepted[t]=r.end
    for t,r in enumerate(observations):
        if t%48==0:check()
        if r is None:continue
        end=int(accepted[t])
        if end>0:
            raw_inner=raw[t,min(end+run,probe-1)]
            residue=end
            if white and opts.cleanup_residual and end-r.first>=4 and end+run*2<probe and np.count_nonzero(ispaper[t,end:end+run*2])>=run*2-1:
                while residue<min(depth,end+residual) and cl[t,residue]>=243 and cur[t,residue].min()>=233 and cast(raw[t,residue],raw_inner)<=32 and rl[t,residue]>=luma(raw_inner)-34 and not distinct_ink(raw[t,residue],raw_inner,opts.protect_color):
                    residue+=1
            flags[t,:end]|=OUTSIDE
            flags[t,end:residue]|=RESIDUAL
            flags[t,residue:min(depth,end+run*2)]|=PAGE
            for d in range(residue,min(depth,end+run*2)):
                if distinct_ink(raw[t,d],raw_inner,opts.protect_color):
                    flags[t,max(residue,d-1):min(depth,d+2)]|=INK
        elif inward[t]>=0:
            flags[t,max(0,inward[t]-1):r.end]|=INK
        elif r.ink:
            reference=raw[t,min(r.end+run,probe-1)]
            for d in range(r.first,r.end):
                if distinct_ink(raw[t,d],reference,opts.protect_color):
                    flags[max(0,t-1):min(n,t+2),max(0,d-1):min(depth,d+2)]|=INK
        if opts.diagnose_noise and end==0 and r.first<=2 and 1<=r.end<=11 and r.contrast>=15:
            flags[t,r.first:r.end]|=np.where(cl[t,r.first:r.end]<dark,NOISE,0).astype(np.uint8)
    span=min(n//2,window*2)
    for t in range(n):
        if span<=t<n-span or accepted[t]:continue
        near=accepted[t:min(n,t+span)] if t<span else accepted[max(0,t-span):t+1]
        near=near[near>0][:23]
        if len(near)<4:continue
        limit=min(depth,int(np.sort(near)[len(near)//2]))
        flags[t,:limit]|=np.where((cl[t,:limit]<dark)&~distinct_ink(raw[t,:limit],raw_paper[1],opts.protect_color),CORNER,0).astype(np.uint8)
    return dict(flags=flags,observed=observed,accepted=accepted,confidence=confidence,rejections=dict(rejects))
