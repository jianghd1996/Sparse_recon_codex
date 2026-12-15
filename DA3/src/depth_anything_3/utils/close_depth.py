"""Align independently predicted close depth to the calibrated long geometry."""
import json
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw

MIN_ALIGNMENT_SAMPLES = 128
MAX_MEDIAN_RELATIVE_ERROR = .15
MAX_LOCAL_RELATIVE_ERROR = .25


def fit_depth_scale(close_z, reference_z):
    valid = (np.isfinite(close_z)&np.isfinite(reference_z)&(close_z > 0)&(reference_z > 0))
    x,y = np.asarray(close_z)[valid],np.asarray(reference_z)[valid]
    stats = dict(status="fallback",sample_count=len(x))
    if len(x) < MIN_ALIGNMENT_SAMPLES:
        return None,dict(stats,reason="insufficient depth overlap")
    ratios = np.log(y/x)
    median = np.median(ratios)
    mad = 1.4826*np.median(abs(ratios-median))
    inliers = abs(ratios-median) <= max(3*mad,.03)
    scale = float(np.exp(np.median(ratios[inliers])))
    relative = abs(x*scale-y)/y
    stats.update(scale=scale,inliers=int(inliers.sum()),
                 median_relative_error=float(np.median(relative)),
                 p95_relative_error=float(np.percentile(relative,95)))
    if stats["median_relative_error"] > MAX_MEDIAN_RELATIVE_ERROR:
        return None,dict(stats,reason="inconsistent close depth shape")
    return scale,dict(stats,status="aligned")


def prepare_close_depth(prediction, native_hw, long_depth, long_k, cameras, close_k, output_dir):
    # Local import avoids a module cycle and shares the same edge-aware sampling.
    from .depth_pointcloud import upsample_depth, sample_surface, unproject, project
    output_dir = Path(output_dir)
    raw = np.asarray(prediction.depth[0],dtype=np.float32)
    if prediction.depth.shape[0] != 1 or raw.ndim != 2:
        raise ValueError("Expected one independently predicted close depth map")
    native = upsample_depth(raw,native_hw)
    h,w = native.shape
    reference = np.full((h,w),np.nan,dtype=np.float32)
    mapping = long_k@cameras[0,:,:3]@cameras[-1,:,:3].T@np.linalg.inv(close_k)
    # Build a reference in close camera Z; rotations can change optical-axis depth.
    for row in range(0,h,128):
        yy,xx = np.mgrid[row:min(row+128,h),:w]
        uv = np.column_stack([xx.ravel(),yy.ravel()])
        mapped = np.c_[uv,np.ones(len(uv))]@mapping.T
        forward = np.isfinite(mapped).all(1)&(mapped[:,2] > 1e-8)
        source = np.full((len(uv),2),np.nan)
        source[forward] = mapped[forward,:2]/mapped[forward,2:]
        valid,z = sample_surface(long_depth,source)
        xyz = unproject(source[valid],z,long_k,cameras[0])
        _,target_z = project(xyz,cameras[-1],close_k)
        block = reference[row:row+128].reshape(-1)
        block[np.flatnonzero(valid)] = target_z
    stride = max(1,int(np.ceil(np.sqrt(h*w/100000))))
    scale,stats = fit_depth_scale(native[::stride,::stride],reference[::stride,::stride])
    np.save(output_dir/"close_depth.npy",raw)
    np.save(output_dir/"close_depth_native.npy",native)
    np.save(output_dir/"close_depth_long_reference.npy",reference)
    aligned = None
    if scale is not None:
        aligned = native*scale
        valid = np.isfinite(aligned)&(aligned > 0)
        overlap = np.isfinite(reference)&(reference > 0)
        relative = np.full_like(reference,np.nan)
        np.divide(abs(aligned-reference),reference,out=relative,where=overlap)
        rejected = overlap&(relative > MAX_LOCAL_RELATIVE_ERROR)
        valid &= ~rejected
        aligned = np.where(valid,aligned,np.nan).astype(np.float32)
        np.save(output_dir/"close_depth_aligned.npy",aligned)
        np.save(output_dir/"close_depth_relative_error.npy",relative)
        stats.update(valid_pixels=int(valid.sum()),rejected_pixels=int(rejected.sum()))
    else:
        for name in ["close_depth_aligned.npy","close_depth_relative_error.npy"]:
            (output_dir/name).unlink(missing_ok=True)
    # Common-range depth previews make a scale error visible immediately.
    good = np.isfinite(reference)&(reference > 0)
    if good.any():
        lo,hi = np.percentile(reference[good],[1,99])
        span = max(hi-lo,abs(float(lo))*.05,1e-6)
        def visualize(z):
            valid = np.isfinite(z)&(z > 0)
            values = np.zeros(z.shape,np.uint8)
            values[valid] = np.rint(np.clip((z[valid]-lo)/span,0,1)*255).astype(np.uint8)
            rgb = cv2.cvtColor(cv2.applyColorMap(values,cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
            rgb[~valid] = 0
            return rgb
        chosen = aligned if aligned is not None else reference
        residual = np.zeros((h,w,3),np.uint8)
        if aligned is not None:
            valid = good&np.isfinite(aligned)
            residual[valid,0] = np.rint(np.clip(abs(aligned[valid]-reference[valid])/
                                                reference[valid]/MAX_LOCAL_RELATIVE_ERROR,0,1)*255).astype(np.uint8)
        size_scale = min(1.,600/w,600/h)
        pw,ph = max(1,round(w*size_scale)),max(1,round(h*size_scale))
        panel = Image.new("RGB",(pw*3,ph+24))
        draw = ImageDraw.Draw(panel)
        for index,(rgb,label) in enumerate(zip([visualize(reference),visualize(chosen),residual],
                ["long depth in close view","aligned close / long fallback","relative error (red)"])):
            panel.paste(Image.fromarray(rgb).resize((pw,ph)),(index*pw,24))
            draw.text((index*pw+3,4),label,fill="white")
        panel.save(output_dir/"close_depth_compare.png")
    else:
        (output_dir/"close_depth_compare.png").unlink(missing_ok=True)
    stats.update(model_depth_hw=list(raw.shape),native_hw=[h,w],
                 max_local_relative_error=MAX_LOCAL_RELATIVE_ERROR,
                 geometry_intrinsic="matched close camera, independent DA3 pose ignored",
                 predicted_intrinsic=np.asarray(prediction.intrinsics[0]).tolist())
    with open(output_dir/"close_depth_alignment.json","w",encoding="utf-8") as file:
        json.dump(stats,file,indent=2)
    print(f"[Close depth alignment] {stats}",flush=True)
    return aligned,stats
