"""Close depth is a scale-invariant surface guide; all XYZ depth comes from long."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

GUIDE_RELATIVE_THRESHOLD = .05
LONG_RELATIVE_JUMP = .05
GUIDANCE_CHUNK_SIZE = 65536


def prepare_close_guidance(prediction, native_hw, output_dir):
    from .depth_pointcloud import upsample_depth
    if prediction.depth.shape[0] != 1:
        raise ValueError("Expected one independently predicted close depth map")
    raw = np.asarray(prediction.depth[0],dtype=np.float32)
    if raw.ndim != 2:
        raise ValueError("Expected a 2D close depth map")
    native = upsample_depth(raw,native_hw)
    valid = np.isfinite(native)&(native > 0)
    edges = np.zeros(native.shape,bool)
    for axis in [0,1]:
        a,b = ([slice(None),slice(None)] for _ in range(2))
        a[axis],b[axis] = slice(None,-1),slice(1,None)
        a,b = tuple(a),tuple(b)
        pair = valid[a]&valid[b]
        jump = np.zeros(pair.shape,bool)
        jump[pair] = abs(np.log(native[a][pair]/native[b][pair])) > np.log1p(GUIDE_RELATIVE_THRESHOLD)
        edges[a] |= jump
        edges[b] |= jump
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    np.save(output_dir/"close_depth.npy",raw)
    np.save(output_dir/"close_depth_native.npy",native)
    Image.fromarray((edges*255).astype(np.uint8)).save(output_dir/"close_depth_edges.png")
    vis = np.zeros(native.shape,np.uint8)
    if valid.any():
        lo,hi = np.percentile(native[valid],[1,99])
        vis[valid] = np.rint(np.clip((native[valid]-lo)/max(hi-lo,1e-6),0,1)*255).astype(np.uint8)
    rgb = cv2.cvtColor(cv2.applyColorMap(vis,cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
    rgb[~valid] = 0
    h,w = native.shape
    scale = min(1.,600/w,600/h)
    pw,ph = max(1,round(w*scale)),max(1,round(h*scale))
    panel = Image.new("RGB",(pw*2,ph+24))
    draw = ImageDraw.Draw(panel)
    for index,(image,label) in enumerate([(Image.fromarray(rgb),"close depth: guide only"),
                                        (Image.fromarray((edges*255).astype(np.uint8)).convert("RGB"),"relative depth edges")]):
        panel.paste(image.resize((pw,ph)),(index*pw,24))
        draw.text((index*pw+3,4),label,fill="white")
    panel.save(output_dir/"close_depth_guidance.png")
    # These describe the retired independent-depth geometry path, not this run.
    for name in ["close_depth_alignment.json","close_depth_aligned.npy",
                 "close_depth_long_reference.npy","close_depth_relative_error.npy","close_depth_compare.png"]:
        (output_dir/name).unlink(missing_ok=True)
    stats = dict(status="guidance_only",geometry_source="long depth",scale_fitting=False,
                 model_depth_hw=list(raw.shape),native_hw=list(native.shape),
                 valid_pixels=int(valid.sum()),edge_pixels=int(edges.sum()),
                 relative_threshold=GUIDE_RELATIVE_THRESHOLD)
    with open(output_dir/"close_depth_guidance.json","w",encoding="utf-8") as file:
        json.dump(stats,file,indent=2)
    print(f"[Close depth guidance] {stats}",flush=True)
    return native,stats


def sample_guided_long_depth(depth, source_uv, close_uv, long_to_close, guidance):
    """Interpolate LONG depth only among anchors on the query's close-depth layer.

    Anchor positions project into close via the calibrated same-center homography.
    Relative close-depth differences select anchors; close depth never supplies Z.
    At a long-depth discontinuity choose one anchor instead of mixing surfaces.
    Invalid/missing guide support falls back to edge-safe long-only sampling.
    """
    from .depth_pointcloud import sample_close_surface
    valid,fallback,nearest_count = sample_close_surface(depth,source_uv)
    values = np.full(len(source_uv),np.nan)
    values[valid] = fallback
    stats = dict(guided_pixels=0,edge_selected_pixels=0,unmatched_guidance_pixels=0,
                 nearest_depth_fallback_pixels=nearest_count)
    h,w = depth.shape
    gh,gw = guidance.shape
    for start in range(0,len(source_uv),GUIDANCE_CHUNK_SIZE):
        stop = min(start+GUIDANCE_CHUNK_SIZE,len(source_uv))
        uv = source_uv[start:stop]
        inside = (np.isfinite(uv).all(1)&(uv[:,0] >= 0)&(uv[:,0] <= w-1)&
                  (uv[:,1] >= 0)&(uv[:,1] <= h-1))
        ids = np.flatnonzero(inside)
        if not len(ids):
            continue
        uv = uv[ids]
        query_uv = np.rint(close_uv[start:stop][ids]).astype(np.int64)
        query_inside = ((query_uv[:,0] >= 0)&(query_uv[:,0] < gw)&
                        (query_uv[:,1] >= 0)&(query_uv[:,1] < gh))
        query = np.full(len(ids),np.nan)
        query[query_inside] = guidance[query_uv[query_inside,1],query_uv[query_inside,0]]
        x,y = np.floor(uv).astype(np.int64).T
        ax,ay = uv[:,0]-x,uv[:,1]-y
        xs = np.column_stack([x,np.minimum(x+1,w-1),x,np.minimum(x+1,w-1)])
        ys = np.column_stack([y,y,np.minimum(y+1,h-1),np.minimum(y+1,h-1)])
        z = depth[ys,xs]
        anchors = np.stack([xs,ys,np.ones_like(xs)],axis=-1)@long_to_close.T
        anchor_inside = np.isfinite(anchors).all(2)&(anchors[:,:,2] > 1e-8)
        anchor_uv = np.zeros(anchors.shape[:2]+(2,))
        np.divide(anchors[:,:,:2],anchors[:,:,2:],out=anchor_uv,where=anchor_inside[:,:,None])
        auv = np.rint(anchor_uv).astype(np.int64)
        anchor_inside &= ((auv[:,:,0] >= 0)&(auv[:,:,0] < gw)&
                          (auv[:,:,1] >= 0)&(auv[:,:,1] < gh))
        guide_z = np.full(z.shape,np.nan)
        guide_z[anchor_inside] = guidance[auv[:,:,1][anchor_inside],auv[:,:,0][anchor_inside]]
        good = (np.isfinite(z)&(z > 0)&np.isfinite(guide_z)&(guide_z > 0)&
                np.isfinite(query[:,None])&(query[:,None] > 0))
        difference = np.full(z.shape,np.inf)
        np.divide(guide_z,query[:,None],out=difference,where=good)
        with np.errstate(divide="ignore",invalid="ignore"):
            difference = np.where(good,abs(np.log(difference)),np.inf)
        match = good&(difference <= np.log1p(GUIDE_RELATIVE_THRESHOLD))
        any_match = match.any(1)
        stats["unmatched_guidance_pixels"] += int((~any_match).sum())
        lo = np.where(match,z,np.inf).min(1)
        hi = np.where(match,z,-np.inf).max(1)
        safe_z = np.where(match,z,0.)
        mean = safe_z.sum(1)/np.maximum(match.sum(1),1)
        smooth = any_match&((hi-lo) <= LONG_RELATIVE_JUMP*mean)
        weights = np.column_stack([(1-ax)*(1-ay),ax*(1-ay),(1-ax)*ay,ax*ay])*match
        sums = weights.sum(1)
        interpolate = smooth&(sums > 1e-8)
        out = np.full(len(ids),np.nan)
        out[interpolate] = ((safe_z*weights).sum(1)[interpolate]/sums[interpolate])
        # Nearest relative-depth match; spatial distance breaks equal-guide ties.
        score = np.where(match,difference+.001*((xs-uv[:,0,None])**2+(ys-uv[:,1,None])**2),np.inf)
        chosen = np.argmin(score,axis=1)
        select = any_match&~interpolate
        out[select] = z[np.flatnonzero(select),chosen[select]]
        global_ids = start+ids[any_match]
        values[global_ids] = out[any_match]
        valid[global_ids] = True
        stats["guided_pixels"] += int(any_match.sum())
        stats["edge_selected_pixels"] += int(select.sum())
    return valid,values[valid],stats
