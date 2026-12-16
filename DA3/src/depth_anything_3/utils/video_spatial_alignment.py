"""Same-phase local residual alignment and separately smoothed video framing."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d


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
