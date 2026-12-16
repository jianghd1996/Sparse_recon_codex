"""Phase-aligned three-video alpha blend: orbit forward while zooming in and out.

Source videos supply all motion. 2D homographies align each phase's lens views;
this does not estimate 3D poses or add physical camera height/translation.
"""
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from .color_alignment import to_linear,to_srgb
from .depth_pointcloud import fit_video_hw,fit_render_hw
from .video_spatial_alignment import LocalRefiner,residual_remap,smooth_geometry,save_alignment_preview,stabilize_alignment,TemporalResidualFilter

NAMES = ('long','mid','close')


def corners(hw):
    h,w = hw
    return np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],np.float64)


def project_quad(matrix, hw):
    pts = np.c_[corners(hw),np.ones(4)]@matrix.T
    if not np.isfinite(pts).all() or (pts[:,2] <= 1e-8).any():
        raise ValueError('Invalid projected lens field of view')
    quad = pts[:,:2]/pts[:,2:]
    if not cv2.isContourConvex(quad.astype(np.float32)) or cv2.contourArea(quad.astype(np.float32),oriented=True) <= 0:
        raise ValueError('Lens field of view is folded or mirrored')
    return quad


def interpolate_quad(a,b,t):
    """Interpolate center and log footprint size, preserving clockwise corner order."""
    ca,cb = a.mean(0),b.mean(0)
    sa = np.sqrt(cv2.contourArea(a.astype(np.float32)))
    sb = np.sqrt(cv2.contourArea(b.astype(np.float32)))
    if min(sa,sb) <= 1e-8:
        raise ValueError('Empty lens footprint')
    shape = (1-t)*(a-ca)/sa+t*(b-cb)/sb
    return (1-t)*ca+t*cb+np.exp((1-t)*np.log(sa)+t*np.log(sb))*shape


def zoom_quad(quads, progress):
    u = float(np.clip(progress,0,1))
    segment = 0 if u <= .5 else 1
    t = u*2-segment
    # Zero first and second derivatives at long/mid/close waypoints.
    eased = t*t*t*(10+t*(-15+6*t))
    return interpolate_quad(quads[segment],quads[segment+1],eased)


def zoom_layer_opacities(homographies,image_hws,quad,progress,start=.5,full=.9):
    """Introduce each detail when its projected FOV covers the zoomed viewport.

    Coverage uses the full stabilized footprint, before edge trimming. A short
    stage envelope guarantees a pure long start and no close before mid zoom.
    The spatial feather still determines per-pixel ownership within that layer.
    """
    if not 0 <= start < full <= 1:
        raise ValueError('Zoom blend coverage thresholds must satisfy 0 <= start < full <= 1')
    viewport = np.asarray(quad,dtype=np.float32)
    area = float(cv2.contourArea(viewport))
    if area <= 0 or not np.isfinite(area):
        raise ValueError('Invalid zoom viewport')
    def smoothstep(x):
        t = float(np.clip(x,0,1))
        return t*t*(3-2*t)
    opacities,coverages = [1.],[1.]
    for lens in [1,2]:
        h = homographies[lens]
        if h is None:
            opacities.append(0.);coverages.append(0.)
            continue
        footprint = project_quad(h,image_hws[lens]).astype(np.float32)
        overlap,_ = cv2.intersectConvexConvex(viewport,footprint,handleNested=True)
        coverage = float(np.clip(overlap/area,0,1))
        # First quarter of each half-zoom eases the layer in, even when two
        # source focal lengths are almost identical. The coverage gate normally
        # dominates for the large focal-length differences of interest here.
        stage = 2*progress-(lens-1)
        gate = smoothstep((coverage-start)/(full-start))*smoothstep(stage/.25)
        opacities.append(gate);coverages.append(coverage)
    return opacities,coverages


def footprint_summary(matrix,previous,source_hw):
    """Diagnostic coordinates are native long pixels, not resized match pixels."""
    if matrix is None:
        return None
    q = project_quad(np.asarray(matrix),source_hw)
    prior = project_quad(np.asarray(previous),source_hw) if previous is not None else None
    return dict(center_long_px=q.mean(0).tolist(),
        bbox_long_px=[*q.min(0).tolist(),*q.max(0).tolist()],
        area_long_px2=float(cv2.contourArea(q.astype(np.float32))),
        max_corner_step_long_px=float(np.linalg.norm(q-prior,axis=1).max()) if prior is not None else None)


def format_match_summary(row):
    """Compact console view; complete diagnostics remain in the JSONL file."""
    def number(value):
        return '-' if value is None else f'{value:.1f}'
    parts = [f"[Match] {row['case']} f={row['frame']}"]
    for name in ['mid','close']:
        lens = row[name]
        pair = lens.get('pair') or {}
        raw,stable = lens.get('raw') or {},lens.get('stabilized') or {}
        state = (lens.get('temporal') or {}).get('status','unknown')
        status = pair.get('method','unavailable')
        if state != 'matched':
            status += '/'+state
        if name == 'close':
            status += '/'+lens['route']
            if pair.get('model'):
                status += '/'+('sim' if pair['model']=='similarity' else 'H')
        detail = (f"{name}={status} n={pair.get('inliers','-')}/{pair.get('matches','-')} "
                  f"err={number(pair.get('median_error_px'))} "
                  f"step={number(raw.get('max_corner_step_long_px'))}->{number(stable.get('max_corner_step_long_px'))}")
        if row.get('layer_opacities') is not None:
            detail += f" a={row['layer_opacities'][NAMES.index(name)]:.2f}"
        adjustment = (lens.get('temporal') or {}).get('adjustment_long_px')
        if adjustment is not None:
            detail += f' adj={adjustment:.1f}'
        if pair.get('errors'):
            reason = ' '.join(str(pair['errors'][-1]).split())
            detail += ' reason='+reason[:80]
        parts.append(detail)
    return ' | '.join(parts)


class VideoReader:
    def __init__(self,path):
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError(f'Cannot open {path}')
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.hw = (int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        if self.count < 2 or min(self.hw) < 2:
            self.close()
            raise ValueError(f'{path} needs at least two frames and valid dimensions')
        if not np.isfinite(self.fps) or self.fps <= 0:
            self.fps = 24.
        self.index,self.frame = -1,None

    def at_phase(self,phase):
        target = int(round(np.clip(phase,0,1)*(self.count-1)))
        if target < self.index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES,0)
            self.index,self.frame = -1,None
        while self.index < target:
            ok,bgr = self.cap.read()
            if not ok:
                raise RuntimeError(f'Cannot decode {self.path} frame {self.index+1}')
            self.frame = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            self.index += 1
        return self.frame

    def close(self):
        self.cap.release()


class PairAligner:
    """Detail->base transform from SIFT keyframes and forward/backward LK tracks."""
    def __init__(self,match_interval=8,max_side=960,max_hold=3,model="homography"):
        self.interval,self.max_side,self.max_hold = int(match_interval),int(max_side),int(max_hold)
        if self.interval < 1 or self.max_side < 32 or self.max_hold < 0:
            raise ValueError('Invalid alignment parameters')
        if model not in {'homography','similarity'}:
            raise ValueError(f'Unknown alignment model: {model}')
        self.model = model
        self.sift = cv2.SIFT_create(nfeatures=5000)
        self.h = None
        self.points = None
        self.previous = None
        self.last_index = -2
        self.age = 0

    def gray(self,image):
        h,w = image.shape[:2]
        scale = min(1.,self.max_side/max(h,w))
        size = (max(2,round(w*scale)),max(2,round(h*scale)))
        small = cv2.resize(image,size,interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small,cv2.COLOR_RGB2GRAY),np.diag([size[0]/w,size[1]/h,1.])

    def fit(self,pb,pd,sb,sd,base_hw,detail_hw):
        if len(pb) < 12:
            raise ValueError(f'Only {len(pb)} correspondences')
        cv2.setRNGSeed(43)
        if self.model == 'similarity':
            # Use a shared isotropic coordinate scale so resize rounding cannot
            # introduce anisotropic scaling into the native-pixel transform.
            scale = float(np.sqrt(sb[0,0]*sb[1,1]))
            norm = np.diag([scale,scale,1.])
            base_pts = pb*(scale/np.diag(sb)[:2])
            detail_pts = pd*(scale/np.diag(sd)[:2])
            affine,mask = cv2.estimateAffinePartial2D(detail_pts,base_pts,
                method=cv2.RANSAC,ransacReprojThreshold=3.,maxIters=3000,
                confidence=.995,refineIters=10)
            if affine is None or mask is None:
                raise ValueError('Similarity fitting failed')
            native = np.linalg.inv(norm)@np.vstack([affine,[0.,0.,1.]])@norm
            h = sb@native@np.linalg.inv(sd)
        else:
            h,mask = cv2.findHomography(pd,pb,cv2.RANSAC,3.,maxIters=3000,confidence=.995)
            if h is None or mask is None:
                raise ValueError('Homography fitting failed')
            native = np.linalg.inv(sb)@h@sd
        keep = mask.ravel().astype(bool)
        if keep.sum() < 12 or keep.mean() < .35:
            raise ValueError(f'Unreliable fit: {keep.sum()}/{len(pb)} inliers')
        area = cv2.contourArea(cv2.convexHull(pd[keep].astype(np.float32)))
        if area < .005*(detail_hw[0]*sd[1,1])*(detail_hw[1]*sd[0,0]):
            raise ValueError('Correspondences cover too little of the detail image')
        native /= native[2,2]
        quad = project_quad(native,detail_hw)
        if cv2.contourArea(quad.astype(np.float32)) > 1.25*base_hw[0]*base_hw[1]:
            raise ValueError('Detail footprint is larger than its wider source')
        projected = cv2.perspectiveTransform(pd[keep].reshape(-1,1,2).astype(np.float64),h).reshape(-1,2)
        errors = np.linalg.norm(projected-pb[keep],axis=1)
        return native,(pb[keep].astype(np.float32),pd[keep].astype(np.float32)),dict(
            model=self.model,matches=len(pb),inliers=int(keep.sum()),median_error_px=float(np.median(errors)),
            p95_error_px=float(np.percentile(errors,95)),error_space='matching base pixels')

    def estimate(self,gb,gd,sb,sd,base_hw,detail_hw):
        kd,dd = self.sift.detectAndCompute(gd,None)
        if dd is None or len(dd) < 12:
            raise ValueError('Not enough detail features')
        bh,bw = gb.shape
        center = np.array([bw/2,bh/2])
        if self.h is not None:
            q = self.h@np.array([detail_hw[1]/2,detail_hw[0]/2,1.])
            if q[2] > 1e-8:
                center = (sb@np.r_[q[:2]/q[2],1.])[:2]
        failures = []
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        for factor in [1.,1.5,2.,3.,4.,6.,8.]:
            cw,ch = max(16,round(bw/factor)),max(16,round(bh/factor))
            left = int(np.clip(round(center[0]-cw/2),0,max(0,bw-cw)))
            top = int(np.clip(round(center[1]-ch/2),0,max(0,bh-ch)))
            crop = gb[top:top+ch,left:left+cw]
            zoom = max(gd.shape)/max(crop.shape)
            resized = cv2.resize(crop,(max(2,round(crop.shape[1]*zoom)),max(2,round(crop.shape[0]*zoom))))
            kb,db = self.sift.detectAndCompute(resized,None)
            if db is None or len(db) < 12:
                continue
            def ratios(a,b):
                return {(m.queryIdx,m.trainIdx) for pair in matcher.knnMatch(a,b,k=2)
                        if len(pair) == 2 for m,n in [pair] if m.distance < .75*n.distance}
            pairs = sorted(ratios(db,dd)&{(b,a) for a,b in ratios(dd,db)})
            pb = np.array([[kb[a].pt[0]/(resized.shape[1]/crop.shape[1])+left,
                            kb[a].pt[1]/(resized.shape[0]/crop.shape[0])+top] for a,_ in pairs],np.float32).reshape(-1,2)
            pd = np.array([kd[b].pt for _,b in pairs],np.float32).reshape(-1,2)
            try:
                h,points,stats = self.fit(pb,pd,sb,sd,base_hw,detail_hw)
                return h,points,dict(stats,method='sift',crop_factor=factor)
            except ValueError as error:
                failures.append(str(error))
        raise ValueError('SIFT alignment failed: '+('; '.join(failures[-2:]) or 'no feature matches'))

    def track(self,gb,gd,sb,sd,base_hw,detail_hw):
        if self.points is None or self.previous is None:
            raise ValueError('No correspondence tracks')
        tracked,masks = [],[]
        for old,new,p in zip(self.previous,(gb,gd),self.points):
            p = p.reshape(-1,1,2)
            q,ok,_ = cv2.calcOpticalFlowPyrLK(old,new,p,None,winSize=(21,21),maxLevel=3)
            if q is None:
                raise ValueError('Optical flow tracking failed')
            back,back_ok,_ = cv2.calcOpticalFlowPyrLK(new,old,q,None,winSize=(21,21),maxLevel=3)
            if back is None:
                raise ValueError('Reverse optical flow tracking failed')
            good = ok.ravel().astype(bool)&back_ok.ravel().astype(bool)&np.isfinite(q.reshape(-1,2)).all(1)
            good &= np.linalg.norm(back.reshape(-1,2)-p.reshape(-1,2),axis=1) < 1.5
            tracked.append(q.reshape(-1,2));masks.append(good)
        good = masks[0]&masks[1]
        h,points,stats = self.fit(tracked[0][good],tracked[1][good],sb,sd,base_hw,detail_hw)
        return h,points,dict(stats,method='tracked')

    def update(self,base,detail,index):
        gb,sb = self.gray(base);gd,sd = self.gray(detail)
        can_track = self.last_index == index-1 and self.points is not None
        prefer_track = can_track and index%self.interval != 0
        attempts = ['track','estimate'] if prefer_track else ['estimate']+(['track'] if can_track else [])
        errors = []
        result = None
        for method in attempts:
            try:
                result = getattr(self,method)(gb,gd,sb,sd,base.shape[:2],detail.shape[:2])
                break
            except (ValueError,cv2.error) as error:
                errors.append(str(error))
        self.previous,self.last_index = (gb,gd),index
        if result is not None:
            self.h,self.points,stats = result
            self.age = 0
            return self.h.copy(),dict(stats,held_frames=0)
        self.points = None
        self.age += 1
        if self.h is not None and self.age <= self.max_hold:
            return self.h.copy(),dict(method='held',model=self.model,held_frames=self.age,errors=errors)
        return None,dict(method='unavailable',model=self.model,held_frames=self.age,errors=errors)


def border_trim_at_frame(frame,trim,transition_frames):
    """Ease from full first-frame coverage to the requested trim."""
    if frame == 0:
        return 0.
    if transition_frames <= 0:
        return float(trim)
    t = min(1.,frame/transition_frames)
    return float(trim*t*t*(3-2*t))


class FrameBlender:
    def __init__(self,image_hws,feather=.08,border_trim=0.):
        if not 0 < feather < .5:
            raise ValueError('Feather fraction must be between 0 and 0.5')
        self.image_hws,self.feather = list(image_hws),float(feather)
        self.border_trim = None
        FrameBlender.set_border_trim(self,border_trim)

    def set_border_trim(self,border_trim):
        if not 0 <= border_trim < .5:
            raise ValueError("Border trim must be between 0 and 0.5")
        if self.border_trim == border_trim:
            return
        self.masks = []
        for i,(h,w) in enumerate(self.image_hws):
            mask = np.ones((h,w),np.float32)
            if i:
                y,x = np.indices((h,w),dtype=np.float32)
                d = np.minimum.reduce([x,w-1-x,y,h-1-y])
                if border_trim:
                    # Trim each axis by its own dimension; feather inward only.
                    d = np.minimum.reduce([x-border_trim*w,w-1-x-border_trim*w,
                                           y-border_trim*h,h-1-y-border_trim*h])
                t = np.clip(d/max(1,self.feather*min(h,w)),0,1)
                mask = cv2.GaussianBlur(t*t*(3-2*t),(0,0),max(.5,.01*min(h,w)))
                if border_trim:
                    mask[d <= 0] = 0
                mask[[0,-1],:] = 0;mask[:,[0,-1]] = 0
            self.masks.append(mask)
        self.border_trim = border_trim

    def render(self,images,homographies,quad,out_hw,residuals=None,download_weights=True,layer_opacities=None):
        h,w = out_hw
        target = cv2.getPerspectiveTransform(quad.astype(np.float32),corners(out_hw).astype(np.float32))
        color = np.zeros((h,w,3),np.float32)
        weights = np.zeros((h,w,3),np.float32)
        for i,(image,source_to_long,mask) in enumerate(zip(images,homographies,self.masks)):
            opacity = 1. if layer_opacities is None else layer_opacities[i]
            if source_to_long is None or opacity <= 0:
                continue
            mask = mask*opacity if opacity < 1. else mask
            matrix = target@source_to_long
            native_matrix = matrix.copy()
            mip_scale = 1.
            rgb,alpha = to_linear(image)*mask[:,:,None],mask
            inverse = np.linalg.inv(matrix)
            q = inverse@np.array([w/2,h/2,1.])
            jac = (inverse[:2,:2]*q[2]-q[:2,None]*inverse[2,:2])/max(q[2]**2,1e-12)
            shrink = np.sqrt(abs(np.linalg.det(jac)))
            level = max(0,int(np.floor(np.log2(max(shrink,1.)))))
            for _ in range(min(level,8)):
                if min(alpha.shape) < 16:
                    break
                rgb,alpha = cv2.pyrDown(rgb),cv2.pyrDown(alpha)
                matrix = matrix@np.diag([2.,2.,1.])
                mip_scale *= 2.
            correction = residuals[i] if residuals is not None else None
            if correction is None:
                warped = cv2.warpPerspective(rgb,matrix,(w,h),flags=cv2.INTER_LINEAR)
                a = cv2.warpPerspective(alpha,matrix,(w,h),flags=cv2.INTER_LINEAR).clip(0,1)
            else:
                mx,my,geometric_valid = residual_remap(native_matrix,correction,out_hw)
                mx,my = mx/mip_scale,my/mip_scale
                warped = cv2.remap(rgb,mx,my,cv2.INTER_LINEAR)*geometric_valid[:,:,None]
                a = cv2.remap(alpha,mx,my,cv2.INTER_LINEAR).clip(0,1)*geometric_valid
            color = warped+color*(1-a[:,:,None])
            weights *= 1-a[:,:,None]
            weights[:,:,i] += a
        coverage = weights.sum(2)
        np.divide(color,coverage[:,:,None],out=color,where=coverage[:,:,None] > 1e-8)
        np.divide(weights,coverage[:,:,None],out=weights,where=coverage[:,:,None] > 1e-8)
        return to_srgb(color),weights if download_weights else None,float((coverage > 1e-8).mean())


def run_spiral_case(case_dir, settings=None):
    cfg = dict(fps=None,frames_per_segment=None,feather_fraction=.08,
               match_interval=1,match_max_side=960,max_hold_frames=1,
               local_alignment=True,flow_max_side=640,flow_fb_threshold=1.5,
               flow_max_shift=24.,trajectory_smoothing=2.,blend_device="cpu",
               enable_zoom=True,zoom_adaptive_blend=True,zoom_blend_start_coverage=.2,
               zoom_blend_full_coverage=.95,zoom_alpha_max_step=.04,detail_border_trim=0.,border_trim_transition_frames=8,
               alignment_smoothing=1.5,alignment_max_step=.025,
               alignment_outlier_threshold=.08,alignment_max_gap=3,
               local_temporal_alpha=.35,local_temporal_max_step=1.5,print_frame_matches=False,
               close_alignment_model="similarity",mid_alignment_smoothing=1.,mid_local_temporal_alpha=.65,
               close_refine_composite=True)
    cfg.update(settings or {})
    case = Path(case_dir)
    if not case.is_dir():
        raise FileNotFoundError(case)
    output = case/'spiral_blending'
    output.mkdir(parents=True,exist_ok=True)
    preview = output/'preview';preview.mkdir(exist_ok=True)
    readers,writers = [],[]
    frame_log = None
    records,timeline = [],[]
    report = dict(status='running',settings=cfg,phase_aligned=True,
                  motion=('source phase always increases; only zoom direction reverses' if cfg['enable_zoom']
                          else 'fixed long field of view; source videos play forward once'))
    started = time.perf_counter()
    try:
        readers = []
        for name in NAMES:
            readers.append(VideoReader(case/f'{name}.mp4'))
        fps = float(readers[0].fps if cfg['fps'] is None else cfg['fps'])
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('FPS must be positive')
        count = (round(readers[0].count/readers[0].fps*fps) if cfg['frames_per_segment'] is None
                 else int(cfg['frames_per_segment']))
        if count < 2:
            raise ValueError('Each output segment needs at least two frames')
        hw = fit_video_hw([r.hw for r in readers]) if cfg['enable_zoom'] else fit_render_hw(readers[0].hw)
        segments = 2 if cfg['enable_zoom'] else 1
        h,w = hw
        def make_blender(trim):
            if cfg['blend_device'] == 'cpu':
                return FrameBlender([r.hw for r in readers],cfg['feather_fraction'],trim)
            from .video_gpu_blend import TensorFrameBlender
            return TensorFrameBlender([r.hw for r in readers],cfg['feather_fraction'],cfg['blend_device'],trim)
        blender = make_blender(0.)
        if not 0 <= cfg['detail_border_trim'] < .5 or cfg['border_trim_transition_frames'] < 0:
            raise ValueError('Invalid border trim or transition length')
        report['blend_device'] = str(cfg['blend_device'])
        report['cuda_visible_devices'] = os.environ.get('CUDA_VISIBLE_DEVICES')
        adaptive_zoom = cfg['enable_zoom'] and cfg['zoom_adaptive_blend']
        if adaptive_zoom and not 0 <= cfg['zoom_blend_start_coverage'] < cfg['zoom_blend_full_coverage'] <= 1:
            raise ValueError('Invalid zoom blend coverage thresholds')
        report['detail_alpha_policy'] = ('viewport_coverage_gate_times_spatial_feather' if adaptive_zoom
                                         else 'geometric_coverage_and_feather_only')
        report['local_confidence_policy'] = 'residual_displacement_only; same-lens global fallback'
        report['matching_backend'] = 'opencv_cpu'
        report['flow_backend'] = 'opencv_cpu' if cfg['local_alignment'] else 'disabled'
        output_paths = ([output/'spiral_long_to_close.mp4',output/'spiral_close_to_long.mp4',output/'spiral_roundtrip.mp4']
                        if cfg['enable_zoom'] else [output/'long_replaced.mp4'])
        for path in output_paths:
            writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w+w%2,h+h%2))
            writers.append(writer)
            if not writer.isOpened():
                raise RuntimeError(f'Cannot open output video {path}')
        aligners = [PairAligner(cfg['match_interval'],cfg['match_max_side'],cfg['max_hold_frames'],model)
                    for model in ['homography',cfg['close_alignment_model'],cfg['close_alignment_model']]]
        for pattern in ['in_*.png','out_*.png','long_*.png','align_*.png']:
            for path in preview.glob(pattern):
                path.unlink()
        geometry = []
        last_mid,last_close = None,None
        alignment_started = time.perf_counter()
        # Offline spatial alignment pass: estimate every phase before smoothing
        # the virtual framing trajectory. Pixel warps retain the raw estimates.
        for j in range(count):
            phase = j/(count-1)
            images = [r.at_phase(phase) for r in readers]
            mid,mid_stats = aligners[0].update(images[0],images[1],j)
            close_mid,close_stats = aligners[1].update(images[1],images[2],j)
            direct_stats = None
            close = mid@close_mid if mid is not None and close_mid is not None else None
            if close is None:
                if last_close is not None:
                    aligners[2].h = last_close.copy()
                close,direct_stats = aligners[2].update(images[0],images[2],j)
            if mid is not None:
                last_mid = mid.copy()
            if close is not None:
                last_close = close.copy()
            if last_close is None:
                records.append(dict(phase=phase,source_frames=[r.index for r in readers],
                    mid=mid_stats,close_via_mid=close_stats,close_direct=direct_stats))
                raise ValueError('Cannot align close to long at the first phase; check videos or matching settings')
            qm = project_quad(last_mid,readers[1].hw) if last_mid is not None else None
            qc = project_quad(last_close,readers[2].hw)
            ql = corners(readers[0].hw)
            if qm is None:
                qm = interpolate_quad(ql,qc,.5)
            quads = [ql,qm,qc]
            homographies = [np.eye(3),mid,close]
            geometry.append((homographies,quads))
            records.append(dict(phase=phase,source_frames=[r.index for r in readers],mid=mid_stats,
                close_via_mid=close_stats,close_direct=direct_stats,
                detail_to_long=[m.tolist() if m is not None else None for m in homographies]))

            if j == 0 or (j+1)%20 == 0 or j == count-1:
                print(f'[Spatial align] {case.name} {j+1}/{count}',flush=True)
        raw_geometry = geometry
        stable_geometry,temporal_stats = stabilize_alignment(raw_geometry,[r.hw for r in readers],
            cfg['alignment_smoothing'],cfg['alignment_max_step'],
            cfg['alignment_outlier_threshold'],cfg['alignment_max_gap'],mid_sigma=cfg['mid_alignment_smoothing'])
        geometry = smooth_geometry(stable_geometry,cfg['trajectory_smoothing'])
        for row,raw,planned,stats in zip(records,raw_geometry,geometry,temporal_stats):
            row['raw_detail_to_long'] = row['detail_to_long']
            row['detail_to_long'] = [h.tolist() if h is not None else None for h in planned[0]]
            row['temporal_alignment'] = stats
            row['raw_view_quads'] = [q.tolist() for q in raw[1]]
            row['planned_view_quads'] = [q.tolist() for q in planned[1]]
        for j,row in enumerate(records):
            previous = records[j-1] if j else {}
            row['footprints'] = {}
            for lens in [1,2]:
                row['footprints'][NAMES[lens]] = dict(
                    raw=footprint_summary(row['raw_detail_to_long'][lens],
                        previous.get('raw_detail_to_long',[None]*3)[lens],readers[lens].hw),
                    stabilized=footprint_summary(row['detail_to_long'][lens],
                        previous.get('detail_to_long',[None]*3)[lens],readers[lens].hw))
        report['alignment_seconds'] = time.perf_counter()-alignment_started
        report['frame_match_log'] = str(output/'match_frames.jsonl')
        frame_log = (output/'match_frames.jsonl').open('w',encoding='utf-8')
        refiner = LocalRefiner(cfg['flow_max_side'],cfg['flow_fb_threshold'],cfg['flow_max_shift']) if cfg['local_alignment'] else None
        local_seconds,composition_seconds,encode_seconds = 0.,0.,0.
        previous_opacities = None
        if not 0 < cfg['zoom_alpha_max_step'] <= 1:
            raise ValueError('zoom_alpha_max_step must be between zero and one')
        for segment in range(segments):
            residual_filters = [TemporalResidualFilter(
                cfg['mid_local_temporal_alpha'] if lens == 1 else cfg['local_temporal_alpha'],
                cfg['local_temporal_max_step']) for lens in range(len(NAMES))]
            for j in range(count):
                phase = j/(count-1)
                images = [r.at_phase(phase) for r in readers]
                homographies,quads = geometry[j]
                t = .5-.5*np.cos(np.pi*phase)
                progress = (t if segment == 0 else 1-t) if cfg['enable_zoom'] else 0.
                quad = zoom_quad(quads,progress) if cfg['enable_zoom'] else corners(readers[0].hw)
                layer_opacities,viewport_coverages = None,None
                if adaptive_zoom:
                    layer_opacities,viewport_coverages = zoom_layer_opacities(homographies,[r.hw for r in readers],
                        quad,progress,cfg['zoom_blend_start_coverage'],cfg['zoom_blend_full_coverage'])
                if layer_opacities is not None:
                    if previous_opacities is not None:
                        limit = cfg['zoom_alpha_max_step']
                        layer_opacities = np.clip(layer_opacities,previous_opacities-limit,previous_opacities+limit).tolist()
                    # Unavailable geometry cannot be rendered; record actual contribution.
                    layer_opacities = [a if homographies[i] is not None else 0. for i,a in enumerate(layer_opacities)]
                    previous_opacities = np.asarray(layer_opacities)
                trim_frame = segment*count+j if adaptive_zoom else j
                trim = border_trim_at_frame(trim_frame,cfg['detail_border_trim'],cfg['border_trim_transition_frames'])
                blender.set_border_trim(trim)
                residuals,local_stats = [None,None,None],{}
                if refiner is not None:
                    local_started = time.perf_counter()
                    for lens in [1,2]:
                        if homographies[lens] is None:
                            residual_filters[lens].reset()
                            continue
                        if lens == 2 and cfg['close_refine_composite']:
                            # Register against the pixels actually below close, including
                            # mid's own residual warp and current opacity. No close feedback.
                            ch,cw = readers[lens].hw
                            ratio = min(1.,cfg['flow_max_side']/max(ch,cw))
                            ref_hw = (max(16,round(ch*ratio)),max(16,round(cw*ratio)))
                            ref_quad = project_quad(homographies[lens],readers[lens].hw)
                            lower_alpha = [1.,1. if layer_opacities is None else layer_opacities[1],0.]
                            reference,_,_ = blender.render(images,homographies,ref_quad,ref_hw,residuals,
                                download_weights=False,layer_opacities=lower_alpha)
                            detail_to_reference = cv2.getPerspectiveTransform(ref_quad.astype(np.float32),
                                corners(ref_hw).astype(np.float32))@homographies[lens]
                            correction,quality,diagnostic = refiner.compute(reference,images[lens],detail_to_reference)
                            quality['reference'] = 'rendered_long_mid_composite'
                        else:
                            correction,quality,diagnostic = refiner.compute(images[0],images[lens],homographies[lens])
                            quality['reference'] = 'long'

                        correction = residual_filters[lens].update(correction)
                        quality['temporal_alpha'] = residual_filters[lens].alpha
                        quality['temporal_max_step_work_px'] = cfg['local_temporal_max_step']
                        residuals[lens] = correction
                        dy,dx = np.indices(correction['confidence'].shape,dtype=np.float32)
                        diagnostic['corrected'] = cv2.remap(diagnostic['target'],
                            dx+correction['flow'][:,:,0],dy+correction['flow'][:,:,1],cv2.INTER_LINEAR)
                        local_stats[NAMES[lens]] = quality
                        if segment == 0 and j in {0,count//2,count-1}:
                            save_alignment_preview(diagnostic,preview/f'align_{NAMES[lens]}_{j:06d}.png')
                    local_seconds += time.perf_counter()-local_started
                composition_started = time.perf_counter()
                # Move the feathered boundary gradually after the trusted first frame.
                rgb,weights,coverage = blender.render(images,homographies,quad,hw,residuals,
                    download_weights=(j in {0,count//2,count-1}),layer_opacities=layer_opacities)
                composition_seconds += time.perf_counter()-composition_started
                timeline.append(dict(output_frame=segment*count+j,segment=segment,phase=phase,
                    unwrapped_phase=segment+phase,zoom_progress=progress,
                    source_frames=[r.index for r in readers],coverage=coverage,target_quad_in_long=quad.tolist(),
                    local_alignment=local_stats,temporal_alignment=records[j]['temporal_alignment'],
                    detail_border_trim=trim,layer_opacities=layer_opacities,viewport_coverages=viewport_coverages))
                # One structured line per rendered frame, flushed for live debugging.
                row = records[j]
                diagnostic = dict(case=case.name,frame=segment*count+j,segment=segment,
                    phase=phase,source_frames=[r.index for r in readers],coverage=coverage,detail_border_trim=trim,
                    zoom_progress=progress,layer_opacities=layer_opacities,viewport_coverages=viewport_coverages,
                    mid=dict(pair=row['mid'],**row['footprints']['mid'],
                             temporal=row['temporal_alignment'].get('1'),local=local_stats.get('mid')),
                    close=dict(route='direct' if row['close_direct'] is not None else 'via_mid',
                               pair=row['close_direct'] if row['close_direct'] is not None else row['close_via_mid'],
                               mid_to_long_pair=row['mid'],**row['footprints']['close'],
                               temporal=row['temporal_alignment'].get('2'),local=local_stats.get('close')))
                line = json.dumps(diagnostic,ensure_ascii=False,allow_nan=False)
                frame_log.write(line+'\n');frame_log.flush()
                if cfg['print_frame_matches']:
                    print(format_match_summary(diagnostic),flush=True)
                if j in {0,count//2,count-1}:
                    prefix = ('in' if segment == 0 else 'out') if cfg['enable_zoom'] else 'long'
                    stem = f'{prefix}_{j:06d}'
                    Image.fromarray(rgb).save(preview/f'{stem}.png')
                    if not cfg['enable_zoom']:
                        base = cv2.resize(images[0],(w,h),interpolation=cv2.INTER_AREA)
                        Image.fromarray(np.concatenate([base,rgb],axis=1)).save(preview/f'{stem}_compare.png')
                    Image.fromarray(np.rint(weights*255).clip(0,255).astype(np.uint8)).save(preview/f'{stem}_weights.png')
                encode_started = time.perf_counter()
                bgr = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
                if h%2 or w%2:
                    bgr = cv2.copyMakeBorder(bgr,0,h%2,0,w%2,cv2.BORDER_CONSTANT)
                writers[segment].write(bgr)
                if cfg['enable_zoom']:
                    writers[2].write(bgr)
                encode_seconds += time.perf_counter()-encode_started
                if j == 0 or (j+1)%20 == 0 or j == count-1:
                    print(f'[Spiral blend] {case.name} {segment+1}/{segments} {j+1}/{count}; phase={phase:.3f}; zoom={progress:.3f}; coverage={coverage:.3f}',flush=True)
        report.update(status='ok',fps=fps,frames_per_segment=count,total_frames=count*segments,
            render_hw=list(hw),input_videos={name:dict(frames=r.count,fps=r.fps,hw=list(r.hw)) for name,r in zip(NAMES,readers)},
            unavailable_mid_phases=sum(row['detail_to_long'][1] is None for row in records),
            unavailable_close_phases=sum(row['detail_to_long'][2] is None for row in records),
            outputs=[str(path) for path in output_paths],local_alignment_seconds=local_seconds,
            composition_seconds=composition_seconds,encode_seconds=encode_seconds)
    except Exception as error:
        report.update(status='failed',error=str(error))
        raise
    finally:
        if frame_log is not None:
            frame_log.close()
        for writer in writers:
            writer.release()
        for reader in readers:
            reader.close()
        report['total_seconds'] = time.perf_counter()-started
        with open(output/'alignment.json','w',encoding='utf-8') as file:
            json.dump(records,file,indent=2)
        with open(output/'timeline.json','w',encoding='utf-8') as file:
            json.dump(timeline,file,indent=2)
        with open(output/'run_report.json','w',encoding='utf-8') as file:
            json.dump(report,file,indent=2)
    return report
