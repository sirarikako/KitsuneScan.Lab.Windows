"""Android rc5-inspired border cleanup, operating on aligned BASE grids.

V1 connected edge runs, V2 profiles and V3 dynamic boundary share immutable
original/current strips. This is a source port, not a runtime-parity claim.
"""
from dataclasses import asdict
from collections import Counter
from time import perf_counter
import numpy as np
from .border_options import BorderConfig, rounded
from .border_rays import (luma,chroma,cast,warm,smooth,connected,profiles,boundary,
                          OUTSIDE,RESIDUAL,INK,NOISE,PAGE,CORNER)

CONNECTED,PROFILE,CA,PA,HARD,THIN=1,2,4,8,16,32
SIDES=("top","bottom","left","right")


def strip(array,side,depth):
    if side=="top":return np.swapaxes(array[:depth],0,1)
    if side=="bottom":return np.swapaxes(array[-depth:][::-1],0,1)
    if side=="left":return array[:,:depth]
    return array[:,-depth:][:,::-1]


def paper_samples(image,check):
    h,w=image.shape[:2]
    x=((.12+(np.arange(40)+.5)*.76/40)*w).astype(int)
    y=((.12+(np.arange(40)+.5)*.76/40)*h).astype(int)
    sample=[]
    for row in y:
        check()
        sample.append(image[row,x])
    cells=np.asarray(sample).reshape(5,8,5,8,3).transpose(0,2,1,3,4).reshape(25,64,3)
    def tiles(minimum,limit,coherent):
        result=[]
        for cell in cells:
            levels=luma(cell)
            p=int(np.sort(levels)[51])
            if p<minimum:continue
            near=cell[(np.abs(levels-p)<=16)&(chroma(cell)<=limit)]
            if len(near)<32:continue
            rgb=np.floor(near.mean(axis=0)+.5).astype(np.int32)
            if coherent and np.count_nonzero(cast(near,rgb)<=18)<32:continue
            result.append((p,rgb))
        return sorted(result,key=lambda x:x[0])
    neutral=tiles(170,32,False);coherent=tiles(114,72,True)
    def estimate(items,spread,check_cast):
        if len(items)<19 or items[-1][0]-items[len(items)//5][0]>spread:return None
        tile=items[len(items)//2]
        if check_cast and sum(cast(q[1],tile[1])<=20 for q in items)<19:return None
        return tile
    neutral_paper=estimate(neutral,47,False)
    white=estimate([t for t in neutral if t[0]>=232 and chroma(t[1])<=20],30,True)
    coherent_paper=estimate(coherent,53,True)
    paper=neutral_paper or coherent_paper
    report=dict(luma=paper[0] if paper else None,chroma=int(chroma(paper[1])) if paper else None,
                coverage=len(coherent)/25,neutralCoverage=len(neutral)/25,
                confidence="white" if white else "neutral_light" if neutral_paper else "coherent_cast" if coherent_paper else "insufficient",
                reason=None if neutral_paper else "not_neutral_light" if coherent_paper else "insufficient_coherent_light_tiles")
    return cells,neutral_paper,white,coherent_paper,report


def paired_coverage(a,b):
    raw=a[3];white=b[2]
    if raw is None or white is None:return 0.
    before=a[0];after=b[0]
    aligned=(luma(before)>=max(110,raw[0]-43))&(cast(before,raw[1])<=20)&(luma(after)>=white[0]-22)&(chroma(after)<=22)
    return float(np.count_nonzero(aligned.sum(axis=1)>=35))/25


def is_smooth_shadow(levels,paper):
    deficit=int(levels[-1]-levels[0])
    if deficit<16 or levels[-1]<max(155,paper-32):return False
    delta=np.diff(levels)
    return bool(np.all(delta<=max(12,deficit*38//100)) and np.count_nonzero(delta>1)>=3 and -delta[delta<0].sum()<=6)


def shadow_profiles(pixels,depth,paper,opts,check):
    n=pixels.shape[0]
    count=max(1,min(48,n//32))
    result=[]
    for i in range(count):
        check()
        a,b=i*n//count,(i+1)*n//count
        sample=pixels[a:b:max(1,(b-a)//48)]
        values=[]
        for k in range(11):
            p=sample[:,rounded(k*depth/10)]
            eligible=cast(p,paper[1])<=29 if opts.boundary_enabled else chroma(p)<=32
            levels=np.sort(luma(p[eligible]))
            if len(sample)<8 or not len(levels):break
            p75=int(levels[(len(levels)*3+3)//4-1])
            if p75<105 or np.count_nonzero(np.abs(levels-p75)<=15)*10<len(sample)*6:break
            values.append(p75)
        result.append(np.array(values) if len(values)==11 and is_smooth_shadow(np.array(values),paper[0]) else None)
    return result


def shadow_fields(raw,cur,depth,raw_paper,target_paper,opts,transition,check):
    before=shadow_profiles(raw,depth,raw_paper,opts,check)
    windows=before if raw is cur else [b if a is not None else None for a,b in zip(before,shadow_profiles(cur,depth,target_paper,opts,check))]
    n=cur.shape[0];gain=np.ones((n,depth),np.float32);background=np.zeros((n,depth),np.uint8)
    normal=np.arange(depth,dtype=np.float64)
    steps=normal*10/depth
    fade=smooth((depth-normal-1)/max(transition,depth/3))
    for t in range(n):
        if t%64==0:check()
        pos=np.clip((t+.5)*len(windows)/n-.5,0,len(windows)-1)
        i=int(pos);frac=pos-i
        left,right=windows[i],windows[min(len(windows)-1,i+1)]
        if left is None and right is None:continue
        support=float(smooth(frac) if left is None else smooth(1-frac) if right is None else 1.)
        if support==0:continue
        vals=right if left is None else left
        local=np.interp(steps,np.arange(11),vals)
        ref=float(vals[-1])
        if left is not None and right is not None:
            local=local*(1-frac)+np.interp(steps,np.arange(11),right)*frac
            ref=ref*(1-frac)+right[-1]*frac
        pixels=cur[t,:depth]
        level=luma(pixels)
        g=1+(np.clip(ref/local,1,1.4)-1)*smooth((level/local-.65)/.30)*smooth((ref+8-level)/18)*fade*support
        limit=24 if opts.protect_color else 42
        reject=chroma(pixels)>=limit
        if raw is not cur:
            reject|=(cast(raw[t,:depth],raw_paper[1])>=limit if opts.boundary_enabled else chroma(raw[t,:depth])>=limit)
        gain[t]=np.where(reject,1,g)
        background[t]=np.floor(local+.5).astype(np.uint8)
    return gain,background,sum(x is not None for x in windows)


def outline(arr,side,depth,ends,values):
    if depth<=0:return
    view=strip(arr,side,depth)
    valid=np.flatnonzero(ends>0)
    view[valid,ends[valid]-1]=values[valid]


def clean_edges(original,current,opts=BorderConfig(),check_cancel=lambda:None,diagnostics=True):
    if original.shape!=current.shape or original.dtype!=np.uint8 or current.dtype!=np.uint8 or current.ndim!=3 or current.shape[2]!=3:
        raise ValueError("Edge cleanup requires aligned RGB8 grids")
    start=perf_counter();h,w=current.shape[:2];short=min(h,w)
    report=dict(requested=asdict(opts),algorithm="rc5_source_port",sides=[],candidates=0,removed=0,protected=0,shadowPixels=0,connectedCandidates=0,profileCandidates=0,connectedRemoved=0,profileRemoved=0,exteriorPixels=0,exteriorRemoved=0,residualRemoved=0,contentProtected=0,noiseCandidates=0,rejected=0)
    images={}
    transition=opts.transition(short)
    report["transitionWidth"]=transition
    if not opts.enabled or short<16:
        reason="disabled" if not opts.enabled else "image_too_small"
        report.update(borderSkip=reason if opts.remove_border else "disabled",shadowSkip=reason if opts.compensate_shadow else "disabled",analysisMs=0)
        return current,report,images
    check_cancel()
    raw_info=paper_samples(original,check_cancel)
    cur_info=raw_info if current is original else paper_samples(current,check_cancel)
    coverage=paired_coverage(raw_info,cur_info) if current is not original and cur_info[2] is not None else None
    legacy=raw_info[1];target=cur_info[1]
    paired=raw_info[3] if coverage is not None and coverage>=.76 else None
    raw_paper=legacy or paired
    paper=target if legacy is not None else cur_info[2]
    can_remove=opts.remove_border and raw_paper is not None and paper is not None
    can_trace=raw_paper is not None and paper is not None and (can_remove and opts.boundary_enabled or opts.diagnose_noise)
    active_boundary=can_remove and opts.boundary_enabled
    white=current is not original and cur_info[2] is not None
    shadow_paper=legacy or (paired if opts.boundary_enabled else None)
    can_shadow=opts.compensate_shadow and shadow_paper is not None and target is not None
    threshold=min(opts.dark_threshold,(raw_paper[0] if raw_paper else 255)-opts.strength_values[2])
    report.update(paperLuma=raw_paper[0] if raw_paper else None,effectiveDarkThreshold=threshold if can_remove else None,
                  originalPaper=raw_info[4],enhancedPaper=cur_info[4],pairedPaperCoverage=coverage,
                  borderPaperSource=("neutral_light" if legacy else "paired_enhanced_white") if can_remove else None,
                  shadowPaperSource=("neutral_light" if legacy else "paired_enhanced_white") if can_shadow else None,
                  paperAnalysisMs=int((perf_counter()-start)*1000))
    if not (can_remove or can_shadow or can_trace):
        report.update(borderSkip="disabled" if not opts.remove_border else "unreliable_light_paper" if raw_paper is None else "unreliable_enhanced_paper",
                      shadowSkip="disabled" if not opts.compensate_shadow else "unreliable_original_shadow_paper" if shadow_paper is None else "unreliable_enhanced_shadow_paper",
                      analysisMs=int((perf_counter()-start)*1000))
        return current,report,images
    legacy_flags=np.zeros((h,w),np.uint8)
    dynamic=np.zeros((h,w),np.uint8)
    corner=np.zeros((h,w),np.uint8)
    inward=np.zeros((h,w),np.uint16)
    gain=np.ones((h,w),np.float32)
    bg=np.zeros((h,w),np.uint8)
    shadow_color_veto=np.zeros((h,w),bool)
    profile_outline=np.zeros((h,w),np.uint8)
    profile_conf=np.zeros((h,w),np.uint8)
    boundary_outline=np.zeros((h,w),np.uint8)
    boundary_conf=np.zeros((h,w),np.uint8)
    edge_data={}
    for side in SIDES:
        check_cancel()
        normal=h if side in ("top","bottom") else w
        depth=min(rounded(normal*opts.search_percent/100),short//3)
        bdepth=min(rounded(normal*opts.max_search_percent/100),short//3) if can_trace else 0
        legacy_probe=min(normal,depth+max(4,depth//3,transition))
        probe=max(legacy_probe,min(normal,bdepth+18)) if can_trace else legacy_probe
        raw=strip(original,side,probe)
        cur=raw if current is original else strip(current,side,probe)
        n=raw.shape[0]
        row=dict(side=side,searchDepth=depth,candidateContact=0,acceptedContact=0,maximumAcceptedDepth=0,shadowWindows=0,
                 profileLength=0,acceptedProfileLength=0,boundarySearchDepth=bdepth,boundaryLength=0)
        edge_data[side]=(depth,None)
        if depth and can_remove:
            rays=connected(raw,depth,legacy_probe,raw_paper[0],opts,short,threshold,check_cancel) if opts.connected else None
            traced=profiles(raw,cur,depth,legacy_probe,raw_paper,paper,opts,short,check_cancel) if opts.profile_enabled else None
            local=strip(legacy_flags,side,depth)
            d=np.arange(depth)[None,:]
            profile_mask=np.zeros(local.shape,bool)
            profile_brown=np.zeros(local.shape,bool)
            if traced is not None:
                ends=np.zeros(n,np.int32);line=np.zeros(n,np.uint8);conf=np.zeros(n,np.uint8)
                for t,p in enumerate(traced):
                    if p is None:continue
                    local[t,p.start:p.end]|=PROFILE
                    ends[t]=p.end;line[t]=2 if p.accepted else 1;conf[t]=p.confidence*255//100
                    if p.accepted:
                        local[t,p.start:p.end]|=PA
                        profile_mask[t,p.start:p.end]=True
                        if p.brown:profile_brown[t,p.start:p.end]=True
                    elif p.rejection in ("COLORED_CONTENT","TEXTURE_OR_BRANCH"):local[t,p.start:p.end]|=HARD
                    if not p.accepted and p.width<=3:local[t,p.start:p.end]|=THIN
                outline(profile_outline,side,depth,ends,line);outline(profile_conf,side,depth,ends,conf)
                valid=[p for p in traced if p is not None];acc=[p for p in valid if p.accepted]
                row.update(profileLength=len(valid),acceptedProfileLength=len(acc),profileRejections=dict(Counter(p.rejection for p in valid if p.rejection)),
                           minimumProfileWidth=min((p.width for p in acc),default=None),maximumProfileWidth=max((p.width for p in acc),default=None),
                           meanProfileWidth=sum(p.width for p in acc)/len(acc) if acc else None,
                           meanOriginalProfileLuma=sum(p.raw_level for p in valid)/len(valid) if valid else None,
                           meanCurrentProfileLuma=sum(p.level for p in valid)/len(valid) if valid else None)
            if rays is not None:
                exists=d<rays["length"][:,None]
                local[exists]|=CONNECTED
                accept=exists&rays["accepted"][:,None]
                local[accept]|=CA
                local[exists&rays["hard"][:,None]&~(profile_mask&profile_brown&rays["color"][:,None])]|=HARD
                local[exists&rays["veto"][:,None]&~rays["hard"][:,None]]|=THIN
                inward_view=strip(inward,side,depth)
                np.maximum(inward_view,np.where(accept,rays["length"][:,None]-d,0).astype(np.uint16),out=inward_view)
                row.update(candidateContact=int(np.count_nonzero(rays["length"])),acceptedContact=int(np.count_nonzero(rays["accepted"])),
                           maximumAcceptedDepth=int(np.max(np.where(rays["accepted"],rays["length"],0))),
                           connectedRejections=rays["rejections"])
                edge_data[side]=(depth,rays)
        if bdepth:
            bd=boundary(raw,cur,bdepth,depth,probe,raw_paper,paper,white,opts,short,check_cancel)
            view=strip(dynamic,side,bdepth);view|=bd["flags"]
            strip(corner,side,bdepth)[:]+=(bd["flags"]&CORNER!=0).astype(np.uint8)
            ends=bd["observed"];line=np.where(bd["accepted"]>0,2,1).astype(np.uint8)
            outline(boundary_outline,side,bdepth,ends,line)
            outline(boundary_conf,side,bdepth,ends,(bd["confidence"]*255//100).astype(np.uint8))
            acc=bd["accepted"][bd["accepted"]>0]
            row.update(boundaryLength=len(acc),boundaryRejections=bd["rejections"],
                       minimumBoundaryWidth=int(acc.min()) if len(acc) else None,maximumBoundaryWidth=int(acc.max()) if len(acc) else None,
                       meanBoundaryWidth=float(acc.mean()) if len(acc) else None)
        if can_shadow and depth>=5:
            sg,sbg,count=shadow_fields(raw,cur,depth,shadow_paper,target,opts,transition,check_cancel)
            view=strip(gain,side,depth);np.maximum(view,sg,out=view)
            view=strip(bg,side,depth)
            view[:]=np.where((view==0)|((sbg>0)&(sbg<view)),sbg,view)
            row["shadowWindows"]=count
            if count and current is not original:
                limit=24 if opts.protect_color else 42
                raw_color=cast(raw[:,:depth],shadow_paper[1]) if opts.boundary_enabled else chroma(raw[:,:depth])
                strip(shadow_color_veto,side,depth)[:]|=raw_color>=limit
        report["sides"].append(row)
    dynamic[corner>=2]|=OUTSIDE
    # Two independently accepted cores may corroborate a corner, not an unsupported whole edge.
    for hs in ("top","bottom"):
        for vs in ("left","right"):
            hd,hr=edge_data[hs];vd,vr=edge_data[vs]
            if hr is None or vr is None or not hd or not vd:continue
            a=hr["first_core" if vs=="left" else "last_core"]
            b=vr["first_core" if hs=="top" else "last_core"]
            if not a or not b:continue
            yi=np.arange(min(hd,a));xi=np.arange(min(vd,b))
            yy=yi if hs=="top" else h-1-yi;xx=xi if vs=="left" else w-1-xi
            dy=yi[:,None];dx=xi[None,:]
            depth=np.minimum(a-dy,b-dx)
            ok=(dy<hr["length"][xx][None,:])&(dx<vr["length"][yy][:,None])&(depth>0)
            block=legacy_flags[np.ix_(yy,xx)]
            ok&=(block&CONNECTED!=0)&(block&HARD==0)&((block&THIN==0)|(block&PA!=0))
            block[ok]|=CA
            legacy_flags[np.ix_(yy,xx)]=block
            block=inward[np.ix_(yy,xx)]
            inward[np.ix_(yy,xx)]=np.maximum(block,np.where(ok,depth,0))
    report["analysisMs"]=int((perf_counter()-start)*1000)
    report["edgeAnalysisMs"]=report["analysisMs"]-report["paperAnalysisMs"]
    check_cancel()
    # Dynamic page ownership and original-image evidence veto precede pixel changes.
    legacy_candidate=legacy_flags&(CONNECTED|PROFILE)!=0
    accept=legacy_flags&(CA|PA)!=0
    veto=(legacy_flags&HARD!=0)|((legacy_flags&THIN!=0)&(legacy_flags&PA==0))
    exterior=dynamic&OUTSIDE!=0
    residual=dynamic&RESIDUAL!=0
    content=((dynamic&INK!=0)|((dynamic&PAGE!=0)&accept&~exterior&~residual)) if active_boundary else np.zeros((h,w),bool)
    owned=(exterior|residual)&~content if active_boundary else np.zeros((h,w),bool)
    gain[(legacy_flags&(CONNECTED|PA)!=0)|(exterior|content if active_boundary else False)|shadow_color_veto]=1
    # Process rows in strips to avoid full-page float RGB copies.
    shadow_start=perf_counter()
    shadow=current.copy()
    for y in range(0,h,128):
        check_cancel()
        sl=slice(y,y+128)
        shadow[sl]=np.floor(np.minimum(current[sl].astype(np.float32)*gain[sl,:,None],255)+.5).astype(np.uint8)
    shadow_mask=np.any(shadow!=current,axis=2)
    report["shadowPixels"]=int(np.count_nonzero(shadow_mask))
    report["shadowMs"]=int((perf_counter()-shadow_start)*1000)
    cleanup_start=perf_counter()
    result=shadow.copy()
    protected=np.zeros((h,w),bool)
    removed=np.zeros((h,w),bool)
    for y in range(0,h,128):
        check_cancel()
        sl=slice(y,y+128);pixel=shadow[sl];fl=legacy_flags[sl]
        is_profile=(fl&PA!=0)&(fl&CA==0)
        colored=chroma(pixel)>=(24 if opts.protect_color else 42)
        blocked=veto[sl]|(accept[sl]&colored&~(is_profile&warm(pixel)))|content[sl]
        protected[sl]=legacy_candidate[sl]&~owned[sl]&blocked
        if can_remove:
            allowed=legacy_candidate[sl]&accept[sl]&~blocked&~owned[sl]&(luma(pixel)<luma(paper[1]))
            frac=np.maximum(smooth(inward[sl].astype(np.float32)/transition),smooth((threshold-luma(pixel))/24.))
            frac=np.where(allowed,np.where(is_profile,1,frac),0)
            mixed=np.floor(pixel.astype(np.float32)*(1-frac[...,None])+paper[1]*frac[...,None]+.5).clip(0,255).astype(np.uint8)
            mixed[owned[sl]]=255 if white else paper[1]
            result[sl]=mixed
        removed[sl]=np.any(result[sl]!=shadow[sl],axis=2)
    report["cleanupMs"]=int((perf_counter()-cleanup_start)*1000)
    def count(a):return int(np.count_nonzero(a))
    rejected=legacy_candidate&~owned&(~accept|protected)
    report.update(candidates=count(legacy_candidate),removed=count(removed),protected=count(protected),
                  connectedCandidates=count(legacy_flags&CONNECTED),profileCandidates=count(legacy_flags&PROFILE),
                  connectedRemoved=count(removed&~owned&(legacy_flags&CA!=0)),profileRemoved=count(removed&~owned&(legacy_flags&CA==0)),
                  rejected=count(rejected),exteriorPixels=count(owned&exterior),exteriorRemoved=count(removed&owned&exterior),
                  residualRemoved=count(removed&owned&~exterior&residual),contentProtected=count(content),noiseCandidates=count(dynamic&NOISE))
    report["borderSkip"]="disabled" if not opts.remove_border else "unreliable_light_paper" if raw_paper is None else "unreliable_enhanced_paper" if paper is None else "no_border_candidates" if report["candidates"]==0 and report["exteriorPixels"]==0 else "no_safe_border_change" if report["removed"]==0 else None
    report["shadowSkip"]="disabled" if not opts.compensate_shadow else "unreliable_original_shadow_paper" if shadow_paper is None else "unreliable_enhanced_shadow_paper" if target is None else "no_reliable_shadow_gain" if report["shadowPixels"]==0 else None
    diag_start=perf_counter()
    if diagnostics:
        def mask(a):return (a!=0).astype(np.uint8)*255
        def overlay(line,colors):
            out=np.zeros((h,w,3),np.uint8)
            for code,color in colors.items():out[line==code]=color
            return out
        if report["candidates"] or report["exteriorPixels"] or report["shadowPixels"]:
            images.update(enhanced_before_border_cleanup=current,enhanced_after_border_cleanup=result)
        if can_remove:
            images.update(border_candidate_mask=mask(legacy_candidate),border_protected_mask=mask(protected),border_cleanup_mask=mask(removed))
            if opts.profile_enabled:
                images.update(border_connected_candidate_mask=mask(legacy_flags&CONNECTED),
                              border_profile_candidate_mask=mask(legacy_flags&PROFILE),border_rejected_mask=mask(rejected))
        if opts.profile_enabled and can_remove and report["profileCandidates"]:
            images.update(border_profile_overlay=overlay(profile_outline,{1:(255,165,34),2:(40,221,101)}),border_profile_confidence=profile_conf)
        if can_trace:
            if active_boundary:
                ol=overlay(boundary_outline,{1:(255,218,53),2:(40,221,101)})
                ol[owned&exterior&(boundary_outline==0)]=(0,216,223)
                ol[content]=(255,48,48)
                images.update(paper_boundary_overlay=ol,paper_boundary_confidence=boundary_conf,
                              exterior_background_mask=mask(owned&exterior),content_protection_mask=mask(content),
                              edge_residual_cleanup_mask=mask(removed&owned&~exterior&residual))
            if opts.diagnose_noise:
                images.update(edge_noise_candidate_mask=mask(dynamic&NOISE),edge_noise_removed_mask=np.zeros((h,w),np.uint8))
        if can_shadow and report["shadowPixels"]:
            images.update(background_estimation=bg,edge_shadow_gain_map=np.where(shadow_mask,np.maximum(1,np.floor((gain-1)/.4*255+.5)),0).clip(0,255).astype(np.uint8),
                          edge_shadow_compensated=shadow)
    report["diagnosticsMs"]=int((perf_counter()-diag_start)*1000)
    check_cancel()
    return (result if report["removed"] or report["shadowPixels"] else current),report,images
