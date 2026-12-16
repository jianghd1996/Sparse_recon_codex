"""Same-phase local residual alignment and separately smoothed video framing."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d,median_filter


def smooth_geometry(geometry,sigma=2.):
    """Smooth only target-view footprints; keep image alignment homographies exact."""
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError('Trajectory smoothing sigma must be nonnegative')
    if not geometry or sigma == 0:
        return geometry
    raw = np.asarray([quads for _,quads in geometry],dtype=np.float64)
    smoothed = gaussian_filter1d(raw,sigma=sigma,axis=0,mode='nearest')
    result = []
    for (matrices,quads),filtered in zip(geometry,smoothed):
        selected = []
        for original,candidate in zip(quads,filtered):
            polygon = candidate.astype(np.float32)
            valid = (np.isfinite(candidate).all() and cv2.isContourConvex(polygon)
                     and cv2.contourArea(polygon,oriented=True) > 1e-8)
            selected.append(candidate if valid else original)
        result.append((matrices,selected))
    return result


def stabilize_alignment(geometry,image_hws,sigma=1.5,max_step=.025,outlier_threshold=.08,max_gap=3,mid_sigma=None):
    """Regularize projected lens corners, then recover homographies (not H entries).

    Distances are relative to the lens footprint diagonal in long coordinates.
    Short missing/outlier runs interpolate offline; longer gaps remain missing.
    The first accepted frame in each run is anchored. Long's camera never moves.
    """
    from .video_spiral_blend import corners,project_quad
    values = [sigma,max_step,outlier_threshold]+([] if mid_sigma is None else [mid_sigma])
    if not np.isfinite(values).all() or min(values) < 0 or max_gap < 0 or int(max_gap) != max_gap:
        raise ValueError('Invalid temporal alignment settings')
    result = [([None if h is None else h.copy() for h in hs],
               [q.copy() for q in qs]) for hs,qs in geometry]
    events = [{} for _ in geometry]
    if not geometry:
        return result,events
    for lens in [1,2]:
        lens_sigma = mid_sigma if lens == 1 and mid_sigma is not None else sigma
        points = np.full((len(geometry),4,2),np.nan)
        status = ['missing']*len(geometry)
        for j,(hs,_) in enumerate(geometry):
            if hs[lens] is not None:
                try:
                    points[j] = project_quad(hs[lens],image_hws[lens])
                    status[j] = 'matched'
                except ValueError:
                    pass
        # A robust temporal median identifies isolated footprint jumps. Preserve
        # the first trusted observation rather than drifting a known first frame.
        valid = np.isfinite(points).all(axis=(1,2))
        ids = np.flatnonzero(valid)
        if len(ids) >= 3 and outlier_threshold:
            filled = np.stack([np.interp(np.arange(len(points)),ids,points[ids,k,d])
                               for k in range(4) for d in range(2)],axis=1).reshape(-1,4,2)
            median = median_filter(filled,size=(5,1,1),mode='nearest')
            diagonal = np.maximum(np.linalg.norm(median[:,2]-median[:,0],axis=1),1.)
            error = np.linalg.norm(points-median,axis=2).max(axis=1)
            rejected = valid&(error > outlier_threshold*diagonal)
            rejected[ids[0]] = False
            points[rejected] = np.nan
            for j in np.flatnonzero(rejected):
                status[j] = 'outlier'
        # Fill only bounded internal gaps, never extend stale matches indefinitely.
        good = np.flatnonzero(np.isfinite(points).all(axis=(1,2)))
        for left,right in zip(good[:-1],good[1:]):
            if 0 < right-left-1 <= max_gap:
                for j in range(left+1,right):
                    points[j] = points[left]+(points[right]-points[left])*(j-left)/(right-left)
                    status[j] += '_interpolated'
        finite = np.isfinite(points).all(axis=(1,2))
        starts = np.flatnonzero(finite&~np.r_[False,finite[:-1]])
        ends = np.flatnonzero(finite&~np.r_[finite[1:],False])+1
        for start,end in zip(starts,ends):
            run = points[start:end].copy()
            filtered = gaussian_filter1d(run,sigma=lens_sigma,axis=0,mode='nearest') if lens_sigma else run.copy()
            filtered[0] = run[0]  # respect the first-frame calibration
            for k in range(1,len(filtered)):
                if max_step:
                    diagonal = max(1.,float(np.linalg.norm(filtered[k-1,2]-filtered[k-1,0])))
                    delta = filtered[k]-filtered[k-1]
                    largest = float(np.linalg.norm(delta,axis=1).max())
                    if largest > max_step*diagonal:
                        filtered[k] = filtered[k-1]+delta*(max_step*diagonal/largest)
            for k,j in enumerate(range(start,end)):
                candidate = filtered[k].astype(np.float32)
                h = cv2.getPerspectiveTransform(corners(image_hws[lens]).astype(np.float32),candidate)
                # Convex/positive-depth checks guard a smoothed projective warp.
                try:
                    projected = project_quad(h,image_hws[lens])
                except ValueError:
                    # Hold the previous accepted warp rather than reintroduce a jump.
                    if k:
                        h = result[j-1][0][lens].copy()
                        projected = result[j-1][1][lens].copy()
                    else:
                        continue
                result[j][0][lens] = h
                result[j][1][lens] = projected
                events[j][str(lens)] = dict(status=status[j],
                    adjustment_long_px=float(np.linalg.norm(projected-run[k],axis=1).max()))
        for j in np.flatnonzero(~finite):
            result[j][0][lens] = None
            events[j][str(lens)] = dict(status=status[j],adjustment_long_px=None)
    return result,events


class TemporalResidualFilter:
    """Filter confidence-weighted local offsets on the detail-attached pixel grid.

    These are small residuals, not optical flow for advancing video content.
    Alpha ownership stays geometric; neither filtering nor confidence fades it.
    """
    def __init__(self,alpha=.35,max_step=1.5):
        if not 0 < alpha <= 1 or not np.isfinite(max_step) or max_step < 0:
            raise ValueError('Invalid local temporal filter settings')
        self.alpha,self.max_step = float(alpha),float(max_step)
        self.previous = None

    def reset(self):
        self.previous = None

    def update(self,correction):
        effective = correction['flow']*correction['confidence'][:,:,None]
        if self.previous is not None and self.previous.shape == effective.shape:
            delta = self.alpha*(effective-self.previous)
            if self.max_step:
                length = np.linalg.norm(delta,axis=2,keepdims=True)
                delta *= np.minimum(1.,self.max_step/np.maximum(length,1e-8))
            effective = self.previous+delta
        self.previous = effective.copy()
        return dict(flow=effective.astype(np.float32),
                    confidence=np.ones(effective.shape[:2],np.float32),scale=correction['scale'])


class LocalRefiner:
    def __init__(self,max_side=640,fb_threshold=1.5,max_shift=24.):
        self.max_side = int(max_side)
        self.fb_threshold,self.max_shift = float(fb_threshold),float(max_shift)
        if self.max_side < 32 or min(self.fb_threshold,self.max_shift) <= 0:
            raise ValueError('Invalid local-flow settings')

    def flow(self,source,target):
        if hasattr(cv2,'DISOpticalFlow_create'):
            return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(source,target,None)
        return cv2.calcOpticalFlowFarneback(source,target,None,.5,4,21,4,7,1.5,0)

    def compute(self,base,detail,detail_to_base):
        h,w = detail.shape[:2]
        ratio = min(1.,self.max_side/max(h,w))
        wh = (max(16,round(w*ratio)),max(16,round(h*ratio)))
        scale = np.diag([wh[0]/w,wh[1]/h,1.])
        mapping = scale@np.linalg.inv(detail_to_base)
        reference = cv2.warpPerspective(base,mapping,wh,flags=cv2.INTER_LINEAR)
        ref_valid = cv2.warpPerspective(np.ones(base.shape[:2],np.float32),mapping,wh) > .99
        target = cv2.resize(detail,wh,interpolation=cv2.INTER_AREA)
        def gray(rgb):
            return cv2.GaussianBlur(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(0,0),.8)
        g0,g1 = gray(reference),gray(target)
        forward,backward = self.flow(g0,g1),self.flow(g1,g0)
        y,x = np.indices(g0.shape,dtype=np.float32)
        mx,my = x+forward[:,:,0],y+forward[:,:,1]
        back = cv2.remap(backward,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        fb = np.linalg.norm(forward+back,axis=2)
        shift = np.linalg.norm(forward,axis=2)
        inside = (np.isfinite(forward).all(2)&np.isfinite(fb)&ref_valid&
                  (mx >= 0)&(mx <= wh[0]-1)&(my >= 0)&(my <= wh[1]-1))
        good = inside&(fb <= self.fb_threshold)&(shift <= self.max_shift)
        confidence = np.where(good,np.clip(1-fb/self.fb_threshold,0,1),0)
        confidence = cv2.GaussianBlur(confidence.astype(np.float32),(0,0),1.)*good
        # Reject invalid residuals rather than remapping through NaNs/huge vectors.
        forward = np.where((inside&(shift <= self.max_shift))[:,:,None],forward,0).astype(np.float32)
        correction = dict(flow=forward,confidence=confidence.astype(np.float32),scale=scale)
        stats = dict(method='dense_residual_flow',work_hw=list(g0.shape),
            confidence_usage='residual_displacement_only',alpha_gating=False,
            reliable_fraction=float(good.mean()),
            median_shift_work_px=float(np.median(shift[good])) if good.any() else None,
            p95_shift_work_px=float(np.percentile(shift[good],95)) if good.any() else None,
            median_forward_backward_error=float(np.median(fb[inside])) if inside.any() else None)
        diagnostic = dict(reference=reference,target=target,
            corrected=cv2.remap(target,x+forward[:,:,0]*confidence,y+forward[:,:,1]*confidence,cv2.INTER_LINEAR),
            confidence=confidence)
        return correction,stats,diagnostic


def residual_remap(matrix,correction,out_hw):
    """Gate residual displacement by confidence; retain the same detail layer.

    Low confidence returns to its global-homography sample, not a wider lens.
    The returned validity is geometric only and must not gate alpha by confidence.
    """
    h,w = out_hw
    y,x = np.indices((h,w),dtype=np.float32)
    inverse = np.linalg.inv(matrix)
    denominator = inverse[2,0]*x+inverse[2,1]*y+inverse[2,2]
    valid = np.isfinite(denominator)&(denominator > 1e-8)
    u,v = np.full((h,w),-1.,np.float32),np.full((h,w),-1.,np.float32)
    np.divide(inverse[0,0]*x+inverse[0,1]*y+inverse[0,2],denominator,out=u,where=valid)
    np.divide(inverse[1,0]*x+inverse[1,1]*y+inverse[1,2],denominator,out=v,where=valid)
    sx,sy = correction['scale'][0,0],correction['scale'][1,1]
    wx,wy = (u*sx).astype(np.float32),(v*sy).astype(np.float32)
    flow = cv2.remap(correction['flow'],wx,wy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    confidence = cv2.remap(correction['confidence'],wx,wy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).clip(0,1)
    return (u+flow[:,:,0]*confidence/sx).astype(np.float32),(v+flow[:,:,1]*confidence/sy).astype(np.float32),valid.astype(np.float32)


def save_alignment_preview(diagnostic,path):
    reference,target = diagnostic['reference'],diagnostic['target']
    before = cv2.addWeighted(reference,.5,target,.5,0)
    after = cv2.addWeighted(reference,.5,diagnostic['corrected'],.5,0)
    mask = np.repeat(np.rint(diagnostic['confidence']*255).clip(0,255).astype(np.uint8)[:,:,None],3,axis=2)
    h,w = reference.shape[:2]
    ratio = min(1.,400/w,300/h)
    pw,ph = max(1,round(w*ratio)),max(1,round(h*ratio))
    panel = Image.new('RGB',(5*pw,ph+24))
    draw = ImageDraw.Draw(panel)
    for i,(rgb,label) in enumerate(zip([reference,target,before,after,mask],
            ['wide in detail view','detail original','global overlap','local overlap','flow reliability'])):
        panel.paste(Image.fromarray(rgb).resize((pw,ph)),(i*pw,24))
        draw.text((i*pw+3,4),label,fill='white')
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    panel.save(path)
