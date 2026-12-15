"""DA3 depth -> pixel-colored XYZRGB -> CPU Z-buffer previews; no Gaussians."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation, Slerp

from .long_geometry import (load_rgb, resize_intrinsics, project, match_lens,
                           select_lens_images, _sample, FEATHER_FRACTION, LensAlignmentError)

MAX_MID_POINTS = 1_000_000
MAX_CLOSE_POINTS = 1_000_000
MAX_RELATIVE_DEPTH_JUMP = 0.05
POINT_RADIUS = 1  # render only: radius 1 covers a 3x3 pixel footprint
VIDEO_SLOWDOWN = 2.0  # preserve FPS, increase sampled frames along the same camera path
WORLD_RADIUS_SCALE = 1.25
REPLACEMENT_DEPTH_TOLERANCE = 0.01
VIDEO_END_ZOOM = 1.25  # endpoint focal length relative to close; 1.0 restores close FOV


def fit_render_hw(image_hw):
    """Fit landscape to 1920x1080, portrait to 1080x1920; do not upscale."""
    h,w = map(int,image_hw)
    if min(h,w) < 1:
        raise ValueError("Image dimensions must be positive")
    bound_h,bound_w = (1920,1080) if h > w else (1080,1920)
    scale = min(1.,bound_h/h,bound_w/w)
    return max(1,round(h*scale)),max(1,round(w*scale))


def fit_video_hw(image_hws):
    """Fixed long-aspect canvas, capped at 1080p and every input's native size."""
    sizes = [tuple(map(int,hw)) for hw in image_hws]
    if not sizes or any(min(hw) < 1 for hw in sizes):
        raise ValueError("Positive input image dimensions are required")
    h,w = fit_render_hw(sizes[0])
    scale = min([1.] + [min(sh/h,sw/w) for sh,sw in sizes])
    return max(1,int(np.floor(h*scale))),max(1,int(np.floor(w*scale)))


def upsample_depth(depth, target_hw):
    """Edge-aware depth resizing consistent with K' = diag(sx,sy,1) K.

    Interpolate only continuous valid cells; elsewhere retain the nearest source
    sample, including its invalid state. This adds samples, not estimated detail.
    """
    depth = np.asarray(depth,dtype=np.float32)
    sh,sw = depth.shape
    th,tw = map(int,target_hw)
    if (sh,sw) == (th,tw):
        return depth.copy()
    if min(sh,sw) < 2 or min(th,tw) < 1:
        raise ValueError("Depth resizing requires source dimensions >=2 and positive target size")
    x = np.clip(np.arange(tw,dtype=np.float64)*sw/tw,0,sw-1)
    x0 = np.minimum(np.floor(x).astype(int),sw-2)
    xn = np.rint(x).astype(int)
    ax = x-x0
    output = np.empty((th,tw),np.float32)
    for start in range(0,th,128):
        stop = min(start+128,th)
        y = np.clip(np.arange(start,stop,dtype=np.float64)*sh/th,0,sh-1)
        y0 = np.minimum(np.floor(y).astype(int),sh-2)
        yn = np.rint(y).astype(int)
        ay = (y-y0)[:,None]
        corners = np.stack([depth[y0[:,None],x0],depth[y0[:,None],x0+1],
                            depth[y0[:,None]+1,x0],depth[y0[:,None]+1,x0+1]],axis=-1)
        continuous = (np.isfinite(corners).all(-1) & (corners.min(-1) > 0) &
                      ((corners.max(-1)-corners.min(-1)) <=
                       MAX_RELATIVE_DEPTH_JUMP*corners.mean(-1)))
        interpolated = ((1-ax)*(1-ay)*corners[...,0] + ax*(1-ay)*corners[...,1] +
                        (1-ax)*ay*corners[...,2] + ax*ay*corners[...,3])
        nearest = depth[yn[:,None],xn]
        output[start:stop] = np.where(continuous,interpolated,nearest)
    return output


def calibrate_lenses(images, long_extrinsic, long_intrinsic):
    """Connect lenses through verified pairs, composing rotations around one center."""
    names = list(images)
    cameras = {"long.jpg":long_extrinsic}
    intrinsics = {"long.jpg":long_intrinsic}
    paths = {"long.jpg":["long.jpg"]}
    homographies = {"long.jpg":np.eye(3)}
    alignment,attempts,attempted = {},[],set()
    pending = [name for name in names if name != "long.jpg"]
    while pending:
        progress = False
        for target in list(pending):
            # Prefer the original direct calibration; use a calibrated neighboring
            # lens if that pair fails. A later pass also supports long->close->mid.
            for source in list(cameras):
                if (source,target) in attempted:
                    continue
                attempted.add((source,target))
                print(f"[Lens alignment] {source} -> {target}",flush=True)
                try:
                    k,relative_r,stats = match_lens(images[source],images[target],intrinsics[source])
                except (ValueError,cv2.error) as error:
                    attempts.append(dict(source=source,target=target,status="failed",error=str(error),
                                         diagnostics=getattr(error,"diagnostics",{})))
                    print(f"[Lens alignment] failed {source} -> {target}: {error}",flush=True)
                    continue
                cameras[target] = relative_r@cameras[source]
                intrinsics[target] = k
                paths[target] = paths[source]+[target]
                h = k@relative_r@np.linalg.inv(intrinsics[source])
                homographies[target] = h@homographies[source]
                attempts.append(dict(source=source,target=target,status="ok"))
                alignment[target] = dict(stats,source_image=source,path=paths[target],
                                         homography_long_to_target=homographies[target].tolist())
                pending.remove(target)
                progress = True
                print(f"[Lens alignment] accepted {' -> '.join(paths[target])}",flush=True)
                break
        if not progress:
            failed_pairs = "; ".join(f"{a['source']} -> {a['target']}: {a['error']}"
                                     for a in attempts if a["status"] == "failed")
            raise LensAlignmentError(f"Cannot align {pending}. {failed_pairs}",
                                     dict(attempts=attempts,completed_matches=alignment))
    for stats in alignment.values():
        stats["pair_attempts"] = attempts
    return (np.stack([cameras[name] for name in names]),
            np.stack([intrinsics[name] for name in names]),alignment)


def unproject(uv, depth, intrinsic, extrinsic):
    """Depth is optical-axis Z, not Euclidean distance along a unit ray."""
    rays = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(intrinsic).T
    camera = rays * np.asarray(depth)[:,None]
    return (camera - extrinsic[:3,3]) @ extrinsic[:3,:3]


def sample_surface(depth, uv):
    """Bilinear Z only within valid, continuous 2x2 depth cells."""
    h,w = depth.shape
    valid = (np.isfinite(uv).all(1) & (uv[:,0] >= 0) & (uv[:,0] < w-1) &
             (uv[:,1] >= 0) & (uv[:,1] < h-1))
    ids = np.flatnonzero(valid)
    x,y = np.floor(uv[ids]).astype(int).T
    corners = np.column_stack([depth[y,x],depth[y,x+1],depth[y+1,x],depth[y+1,x+1]])
    continuous = (np.isfinite(corners).all(1) & (corners.min(1) > 0) &
                  ((corners.max(1)-corners.min(1)) <=
                   MAX_RELATIVE_DEPTH_JUMP*corners.mean(1)))
    valid[ids[~continuous]] = False
    ids,x,y,corners = ids[continuous],x[continuous],y[continuous],corners[continuous]
    ax,ay = uv[ids,0]-x,uv[ids,1]-y
    weights = np.column_stack([(1-ax)*(1-ay),ax*(1-ay),(1-ax)*ay,ax*ay])
    return valid,(corners*weights).sum(1)


def sample_close_surface(depth, uv):
    """Use bilinear depth on smooth cells, nearest finite depth at discontinuities.

    No averaging across depth boundaries; genuinely invalid/out-of-view samples
    remain holes. This retains close texture samples rejected by smoothness checks.
    """
    valid,z = sample_surface(depth,uv)
    values = np.full(len(uv),np.nan)
    values[valid] = z
    h,w = depth.shape
    candidates = np.flatnonzero(~valid & np.isfinite(uv).all(1) &
        (uv[:,0] >= 0)&(uv[:,0] <= w-1)&(uv[:,1] >= 0)&(uv[:,1] <= h-1))
    x,y = np.rint(uv[candidates]).astype(np.int64).T
    nearest = depth[y,x]
    good = np.isfinite(nearest)&(nearest > 0)
    ids = candidates[good]
    valid[ids] = True
    values[ids] = nearest[good]
    return valid,values[valid],len(ids)


def _feather(uv, hw):
    h,w = hw
    edge = np.minimum.reduce([uv[:,0],w-1-uv[:,0],uv[:,1],h-1-uv[:,1]])
    weight = np.clip(edge/max(1,FEATHER_FRACTION*min(h,w)),0,1)
    weight = np.nan_to_num(weight,nan=0.)
    return weight*weight*(3-2*weight)


def _paint(points, colors, camera, intrinsic, image):
    output = colors.copy()
    uv,z = project(points,camera,intrinsic)
    h,w = image.shape[:2]
    visible = (np.isfinite(uv).all(1) & (z > 0) & (uv[:,0] >= 0) &
               (uv[:,0] <= w-1) & (uv[:,1] >= 0) & (uv[:,1] <= h-1))
    ids = np.flatnonzero(visible)
    weight = _feather(uv[ids],(h,w))[:,None]
    output[ids] = (1-weight)*output[ids] + weight*_sample(image,uv[ids])
    return output


def replacement_mask(points, camera, intrinsic, image_hw, sampling_hw, step, sample_depth,
                     exclusive=False):
    """Remove coarse centers only in the interior of valid fine-sample coverage."""
    mask = np.zeros(len(points),dtype=bool)
    if not len(points) or not np.isfinite(sample_depth).any():
        return mask
    uv,z = project(points,camera,intrinsic)
    sh,sw = sampling_hw
    valid = (np.isfinite(uv).all(1)&np.isfinite(z)&(z > 0)&
             (_feather(uv,image_hw) >= 1-1e-6))
    ids = np.flatnonzero(valid)
    grid = np.rint((uv[ids]-(step/2-.5))/step).astype(np.int64)
    inside = (grid[:,0] >= 0)&(grid[:,0] < sw)&(grid[:,1] >= 0)&(grid[:,1] < sh)
    ids,grid = ids[inside],grid[inside]
    fine_z = sample_depth[grid[:,1],grid[:,0]]
    same_surface = np.isfinite(fine_z)&(fine_z > 0)
    if not exclusive:
        same_surface &= abs(z[ids]-fine_z) <= REPLACEMENT_DEPTH_TOLERANCE*fine_z
    mask[ids[same_surface]] = True
    return mask


def build_cloud(depth, long_k, cameras, pixel_ks, images, return_stages=False, close_depth=None):
    """Pixel-colored surface samples in long -> mid -> close priority order."""
    names = list(images)
    if names[0] != "long.jpg" or len(names) != len(cameras) or len(names) != len(pixel_ks):
        raise ValueError("Camera and image order must match, starting with long.jpg")
    depth = np.asarray(depth,dtype=np.float64)
    h,w = depth.shape
    y,x = np.indices((h,w))
    grid = np.column_stack([x.ravel(),y.ravel()])
    valid = np.isfinite(depth.ravel()) & (depth.ravel() > 0)
    uv = grid[valid]
    if not len(uv):
        raise ValueError("DA3 has no finite positive depth pixels")
    baseline = unproject(uv,depth.ravel()[valid],long_k,cameras[0]).astype(np.float32)
    long_hw = images["long.jpg"].shape[:2]
    original_colors = _sample(images["long.jpg"],uv*[long_hw[1]/w,long_hw[0]/h])
    points,colors = baseline.copy(),original_colors.copy()
    radii = (WORLD_RADIUS_SCALE*depth.ravel()[valid] /
             np.sqrt(abs(long_k[0,0]*long_k[1,1]))).astype(np.float32)
    source_ids = np.zeros(len(baseline),np.uint8)
    regions = {}
    stages = {"_world_radii":{"long":radii},"_source_ids":{"long":source_ids},
              "_regions":{"long":{}}}
    stats = dict(long_points=len(baseline),invalid_long_depth=int((~valid).sum()),
                 point_radius=POINT_RADIUS,lenses={})
    for lens,name in enumerate(names[1:],start=1):
        image = images[name]
        mh,mw = image.shape[:2]
        colors = _paint(points,colors,cameras[lens],pixel_ks[lens],image)
        budget = MAX_CLOSE_POINTS if name == "close.jpg" else MAX_MID_POINTS
        exclusive_close = name == "close.jpg"
        own_depth = close_depth is not None and exclusive_close
        step = 1 if exclusive_close else max(1,int(np.ceil(np.sqrt(mh*mw/budget))))
        yy,xx = np.meshgrid(np.arange(step/2-.5,mh if exclusive_close else mh-1,step),
                            np.arange(step/2-.5,mw if exclusive_close else mw-1,step),indexing="ij")
        target_uv = np.column_stack([xx.ravel(),yy.ravel()])
        mapping = long_k @ cameras[0,:,:3] @ cameras[lens,:,:3].T @ np.linalg.inv(pixel_ks[lens])
        mapped = np.column_stack([target_uv,np.ones(len(target_uv))]) @ mapping.T
        forward = np.isfinite(mapped).all(1) & (mapped[:,2] > 1e-8)
        source = np.full((len(target_uv),2),np.nan)
        source[forward] = mapped[forward,:2]/mapped[forward,2:3]
        nearest_filled = 0
        if exclusive_close:
            long_valid,long_z,nearest_filled = sample_close_surface(depth,source)
        else:
            long_valid,long_z = sample_surface(depth,source)
        long_target_z = np.full(len(target_uv),np.nan)
        old_xyz = unproject(source[long_valid],long_z,long_k,cameras[0])
        _,long_target_z[long_valid] = project(old_xyz,cameras[lens],pixel_ks[lens])
        if own_depth:
            if np.shape(close_depth) != (mh,mw):
                raise ValueError("Aligned close depth must match native close image size")
            own_z = np.asarray(close_depth)[target_uv[:,1].astype(int),target_uv[:,0].astype(int)]
            own_valid = np.isfinite(own_z)&(own_z > 0)
            blend = _feather(target_uv,(mh,mw))
            # Missing close depth falls back to long. Missing long is filled only
            # in the close interior, where no geometric edge transition is needed.
            target_z_all = long_target_z.copy()
            both = long_valid&own_valid
            target_z_all[both] = ((1-blend[both])*long_target_z[both]+
                                  blend[both]*own_z[both])
            fill = ~long_valid&own_valid&(blend >= 1-1e-6)
            target_z_all[fill] = own_z[fill]
            valid_lens = np.isfinite(target_z_all)&(target_z_all > 0)
            new_points = unproject(target_uv[valid_lens],target_z_all[valid_lens],
                                   pixel_ks[lens],cameras[lens]).astype(np.float32)
            own_used = int((both&(blend > 0)|fill).sum())
        else:
            valid_lens = long_valid
            new_points = old_xyz.astype(np.float32)
            own_used = 0
        _,target_z = project(new_points,cameras[lens],pixel_ks[lens])
        # Remove the old long-based surface using its original depth, rather than
        # the changed close depth (otherwise a legitimate refinement leaves two layers).
        support_depth = np.where(valid_lens,long_target_z,np.inf)
        if own_depth:
            # Close owns valid interior pixels even when its refined surface
            # differs from old long/mid depths; retain coarse points only in gaps.
            support_depth = np.where(valid_lens,target_z_all,np.inf)
        # Close texture ownership does not depend on independent depth fitting.
        # A geometry fallback must not re-enable coarse long/mid disk leakage.
        remove = replacement_mask(points,cameras[lens],pixel_ks[lens],(mh,mw),
                                  yy.shape,step,support_depth.reshape(yy.shape),exclusive=exclusive_close)
        target_uv,source = target_uv[valid_lens],source[valid_lens]
        supported_long = long_valid[valid_lens]
        removed = int(remove.sum())
        points,colors,radii,source_ids = [value[~remove] for value in (points,colors,radii,source_ids)]
        new_radii = (WORLD_RADIUS_SCALE*step*target_z /
                     np.sqrt(abs(pixel_ks[lens,0,0]*pixel_ks[lens,1,1]))).astype(np.float32)
        new_colors = _sample(image,target_uv)
        new_colors[supported_long] = _sample(images["long.jpg"],
            source[supported_long]*[long_hw[1]/w,long_hw[0]/h])
        # Border colors inherit the previous lenses, not raw long RGB; otherwise
        # close's feather boundary would reintroduce a long-colored seam over mid.
        for previous in range(1,lens):
            new_colors = _paint(new_points,new_colors,cameras[previous],pixel_ks[previous],images[names[previous]])
        weight = _feather(target_uv,(mh,mw))[:,None]
        new_colors = (1-weight)*new_colors + weight*_sample(image,target_uv)
        points = np.concatenate([points,new_points])
        colors = np.concatenate([colors,new_colors])
        radii = np.concatenate([radii,new_radii])
        source_ids = np.concatenate([source_ids,np.full(len(new_points),lens,np.uint8)])
        regions[lens] = dict(extrinsic=cameras[lens],intrinsic=pixel_ks[lens],image_hw=(mh,mw),
                             feather_fraction=FEATHER_FRACTION,exclusive=exclusive_close)
        label = Path(name).stem
        lens_stats = dict(points=len(new_points),sample_step=step,
                          geometry_source="close DA3 aligned to long" if own_depth else "long depth",
                          own_depth_pixels=own_used,exclusive_interior=exclusive_close,
                          nearest_depth_fallback_pixels=nearest_filled,
                          rejected_samples=int((~valid_lens).sum()),removed_coarse_points=removed)
        stats["lenses"][label] = lens_stats
        stats[f"{label}_points"] = len(new_points)
        stats[f"{label}_sample_step"] = step
        stats[f"rejected_{label}_samples"] = lens_stats["rejected_samples"]
        stats[f"removed_{label}_coarse_points"] = removed
        print(f"[Point-cloud replacement] {name}: removed={removed}, added={len(new_points)}, "
              f"retained={len(points)}",flush=True)
        if return_stages:
            stages[label] = (points, np.rint(np.clip(colors,0,1)*255).astype(np.uint8))
            stages["_world_radii"][label] = radii
            stages["_source_ids"][label] = source_ids
            stages["_regions"][label] = regions.copy()
    stats["total_points"] = len(points)
    stats["retained_by_source"] = {name:int((source_ids == i).sum()) for i,name in enumerate(names)}
    rgb = np.rint(np.clip(colors,0,1)*255).astype(np.uint8)
    original_rgb = np.rint(np.clip(original_colors,0,1)*255).astype(np.uint8)
    result = (baseline,original_rgb,points,rgb,stats)
    return result+(stages,) if return_stages else result


def save_xyzrgb(points, colors, path):
    """Ordinary XYZRGB PLY, no SH / opacity / covariance fields."""
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if points.shape != colors.shape or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected matching N x 3 point and RGB arrays")
    if not np.isfinite(points).all():
        raise ValueError("Non-finite point positions")
    dtype = np.dtype([(name,"<f4") for name in ("x","y","z")] +
                     [(name,"u1") for name in ("red","green","blue")])
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    temporary = path.with_suffix(path.suffix+".tmp")
    try:
        with open(temporary,"wb") as file:
            file.write(header.encode("ascii"))
            for start in range(0,len(points),131072):
                xyz,rgb = points[start:start+131072],colors[start:start+131072]
                rows = np.empty(len(xyz),dtype=dtype)
                for axis,name in enumerate(("x","y","z")):
                    rows[name] = xyz[:,axis]
                for axis,name in enumerate(("red","green","blue")):
                    rows[name] = rgb[:,axis]
                rows.tofile(file)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def render_points(points, colors, extrinsic, intrinsic, image_hw, radius=POINT_RADIUS):
    """Nearest optical-axis Z wins. Later samples win exact-depth ties (mid priority)."""
    if not isinstance(radius,(int,np.integer)) or radius < 0:
        raise ValueError("Point radius must be a nonnegative integer")
    h,w = map(int,image_hw)
    uv,z = project(points,extrinsic,intrinsic)
    valid = (np.isfinite(uv).all(1) & np.isfinite(z) & (z > 1e-6) &
             (uv[:,0] >= -radius-.5) & (uv[:,0] < w+radius-.5) &
             (uv[:,1] >= -radius-.5) & (uv[:,1] < h+radius-.5))
    ids = np.flatnonzero(valid)
    pixels = np.rint(uv[ids]).astype(np.int64)
    zbuffer = np.full(h*w,np.inf)
    offsets = [(dx,dy) for dy in range(-radius,radius+1) for dx in range(-radius,radius+1)]
    for dx,dy in offsets:
        x,y = pixels[:,0]+dx,pixels[:,1]+dy
        inside = (x >= 0)&(x < w)&(y >= 0)&(y < h)
        np.minimum.at(zbuffer,y[inside]*w+x[inside],z[ids[inside]])
    winner = np.full(h*w,-1,dtype=np.int64)
    for dx,dy in offsets:
        x,y = pixels[:,0]+dx,pixels[:,1]+dy
        inside = (x >= 0)&(x < w)&(y >= 0)&(y < h)
        flat = y[inside]*w+x[inside]
        point_ids = ids[inside]
        nearest = z[point_ids] == zbuffer[flat]
        np.maximum.at(winner,flat[nearest],point_ids[nearest])
    rgb = np.zeros((h*w,3),np.uint8)
    hit = winner >= 0
    rgb[hit] = colors[winner[hit]]
    return rgb.reshape(h,w,3),zbuffer.reshape(h,w)


def extend_zoom_endpoint(intrinsics, image_hw, factor=None):
    """Zoom around close image center, not its possibly off-center principal point.

    Intrinsics must already be scaled to the video's fixed canvas. Left-multiply
    by a pixel-space zoom about (W/2,H/2), so that close's center ray still lands
    at the output center. Pose and the other cameras' intrinsics stay unchanged.
    """
    factor = VIDEO_END_ZOOM if factor is None else float(factor)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Endpoint zoom must be positive and finite")
    h,w = map(float,image_hw)
    if not np.isfinite([h,w]).all() or min(h,w) <= 0:
        raise ValueError("Video dimensions must be positive and finite")
    result = np.asarray(intrinsics,dtype=np.float64).copy()
    zoom = np.array([[factor,0.,(1-factor)*w/2],
                     [0.,factor,(1-factor)*h/2],
                     [0.,0.,1.]])
    result[-1] = zoom @ result[-1]
    return result


def zoom_path(cameras, intrinsics, frame_count):
    if frame_count < 2:
        raise ValueError("At least two zoom frames are required")
    a,b = cameras[0],cameras[-1]
    t = np.linspace(0,1,frame_count)
    c2w = Slerp([0,1],Rotation.from_matrix(np.stack([a[:,:3].T,b[:,:3].T])))(t).as_matrix()
    centers = (1-t[:,None])*(-a[:,:3].T@a[:,3]) + t[:,None]*(-b[:,:3].T@b[:,3])
    r = c2w.transpose(0,2,1)
    extr = np.concatenate([r,-np.einsum("nij,nj->ni",r,centers)[...,None]],axis=2)
    ks = (1-t[:,None,None])*intrinsics[0] + t[:,None,None]*intrinsics[-1]
    extr[0],extr[-1] = a,b
    return extr,ks


def save_zoom_video(points, colors, cameras, intrinsics, image_hw, path, frame_count=81, fps=24,
                    renderer=None, render_device=None):
    from .pointcloud_gpu import TorchPointRenderer
    h,w = map(int,image_hw)
    poses,ks = zoom_path(cameras,intrinsics,frame_count)
    owned_renderer = renderer is None
    if owned_renderer:
        renderer = TorchPointRenderer(points,colors,device=render_device)
    path = Path(path)
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w+w%2,h+h%2))
    if not writer.isOpened():
        writer.release()
        if owned_renderer:
            renderer.close()
        raise RuntimeError(f"Cannot open point-cloud video {path}")
    render_seconds,encode_seconds = 0.,0.
    try:
        for i,(e,k) in enumerate(zip(poses,ks)):
            start = time.perf_counter()
            rgb,_ = renderer.render(e,k,(h,w),radius=POINT_RADIUS,download_depth=False)
            render_seconds += time.perf_counter()-start  # image readback synchronizes CUDA
            start = time.perf_counter()
            frame = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            if h%2 or w%2:
                frame = cv2.copyMakeBorder(frame,0,h%2,0,w%2,cv2.BORDER_CONSTANT)
            writer.write(frame)
            encode_seconds += time.perf_counter()-start
            if i == 0 or (i+1)%10 == 0 or i+1 == frame_count:
                print(f"[Point-cloud zoom] {i+1}/{frame_count}",flush=True)
    finally:
        start = time.perf_counter()
        writer.release()
        encode_seconds += time.perf_counter()-start
        if owned_renderer:
            renderer.close()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Empty point-cloud video {path}")
    with open(path.with_suffix(".json"),"w",encoding="utf-8") as file:
        json.dump(dict(fps=fps,frame_count=frame_count,extrinsics=poses.tolist(),
                       intrinsics=ks.tolist(),render_device=str(renderer.device),
                       render_and_download_seconds=render_seconds,encode_seconds=encode_seconds),
                  file,indent=2)
    print(f"[Point-cloud video] device={renderer.device}; render+download={render_seconds:.3f}s; "
          f"CPU encode={encode_seconds:.3f}s",flush=True)


def run_depth_pointcloud(prediction, image_paths, output_dir, frame_count=81, render_device=None,
                         close_prediction=None):
    names = ("long.jpg","mid.jpg","close.jpg")
    selected = select_lens_images(image_paths,active_names=names)
    by_name = {Path(path).name:path for path in selected}
    images = {name:load_rgb(by_name[name]) for name in names}
    if prediction.depth.shape[0] != 1 or prediction.extrinsics.shape[0] != 1:
        raise ValueError("Expected depth prediction on long.jpg only")
    model_depth = np.asarray(prediction.depth[0],dtype=np.float32)
    model_hw = model_depth.shape
    hw = images["long.jpg"].shape[:2]
    depth = upsample_depth(model_depth,hw)
    long_k = resize_intrinsics(prediction.intrinsics[0],model_hw,hw)
    long_e = np.asarray(prediction.extrinsics[0],dtype=np.float64)[:3,:4].copy()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    # Nested DA3 scales BOTH depth and extrinsic translations. Unlike its Gaussian
    # output (created before that scaling), these must be used together directly.
    long_native_k = resize_intrinsics(long_k,hw,images["long.jpg"].shape[:2])
    try:
        cameras,pixel_ks,alignment = calibrate_lenses(images,long_e,long_native_k)
    except (ValueError,cv2.error) as error:
        with open(output_dir/"pointcloud_stats.json","w",encoding="utf-8") as file:
            json.dump(dict(status="failed",stage="lens alignment",error=str(error),
                           diagnostics=getattr(error,"diagnostics",{})),file,indent=2)
        raise
    render_hws = {name:fit_render_hw(image.shape[:2]) for name,image in images.items()}
    render_ks = np.stack([resize_intrinsics(k,images[name].shape[:2],render_hws[name])
                          for name,k in zip(images,pixel_ks)])
    aligned_close = None
    close_depth_stats = dict(status="not_provided")
    if close_prediction is not None:
        from .close_depth import prepare_close_depth
        aligned_close,close_depth_stats = prepare_close_depth(
            close_prediction,images["close.jpg"].shape[:2],depth,long_k,
            cameras,pixel_ks[-1],output_dir)
    # Use original close colors; keep lighting fitting disabled.
    lighting_stats = dict(status="disabled",reference="long.jpg",target="close.jpg")
    (output_dir/"close_lighting_adjusted.png").unlink(missing_ok=True)
    with open(output_dir/"lighting_alignment.json","w",encoding="utf-8") as file:
        json.dump(lighting_stats,file,indent=2)
    baseline,baseline_rgb,points,colors,stats,stages = build_cloud(
        depth,long_k,cameras,pixel_ks,images,return_stages=True,close_depth=aligned_close)
    mid_points,mid_colors = stages["mid"]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    save_xyzrgb(baseline,baseline_rgb,output_dir/"long_only.ply")
    save_xyzrgb(mid_points,mid_colors,output_dir/"long_mid.ply")
    save_xyzrgb(points,colors,output_dir/"long_mid_close.ply")
    np.save(output_dir/"point_world_radii.npy",stages["_world_radii"]["close"])
    np.save(output_dir/"point_source_ids.npy",stages["_source_ids"]["close"])
    np.save(output_dir/"long_depth.npy",model_depth)
    np.save(output_dir/"long_depth_native.npy",depth)
    valid = np.isfinite(depth)&(depth > 0)
    low,high = np.percentile(depth[valid],[1,99])
    depth_vis = np.zeros(hw,np.uint8)
    depth_vis[valid] = (np.rint(np.clip((high-depth[valid])/max(high-low,1e-6),0,1)*255).astype(np.uint8)
                        if high > low else 255)
    Image.fromarray(depth_vis).save(output_dir/"long_depth.png")
    preview = output_dir/"preview"
    preview.mkdir(exist_ok=True)
    from .pointcloud_gpu import TorchPointRenderer, MIN_PIXEL_RADIUS, MAX_PIXEL_RADIUS
    coverage = {}
    source_coverage = {}
    renderers = []
    try:
        for label,xyz,rgb in [("long",baseline,baseline_rgb),("mid",mid_points,mid_colors),
                              ("close",points,colors)]:
            renderers.append(TorchPointRenderer(xyz,rgb,device=render_device,
                                                world_radii=stages["_world_radii"][label],
                                                source_ids=stages["_source_ids"][label],
                                                replacement_regions=stages["_regions"][label],
                                                replacement_depth_tolerance=REPLACEMENT_DEPTH_TOLERANCE))
        actual_render_device = str(renderers[-1].device)
        print(f"[Point-cloud render] device={actual_render_device}; resident scenes="
              f"{[renderer.count for renderer in renderers]}",flush=True)
        for name,e,k in zip(images,cameras,render_ks):
            stem = Path(name).stem
            view_hw = render_hws[name]
            original,_ = renderers[0].render(e,k,view_hw,radius=POINT_RADIUS,download_depth=False)
            mid_render,_ = renderers[1].render(e,k,view_hw,radius=POINT_RADIUS,download_depth=False)
            fused,rendered_depth = renderers[2].render(e,k,view_hw,radius=POINT_RADIUS)
            labels = renderers[2].source_map(view_hw)
            palette = np.array([[0,0,0],[255,0,0],[0,255,0],[0,0,255]],np.uint8)
            Image.fromarray(palette[labels+1]).save(preview/f"{stem}_sources.png")
            vh,vw = view_hw
            yy,xx = np.mgrid[:vh,:vw]
            native_uv = np.column_stack([xx.ravel()*images[name].shape[1]/vw,
                                        yy.ravel()*images[name].shape[0]/vh])
            core = (_feather(native_uv,images[name].shape[:2]) >= 1-1e-6).reshape(vh,vw)
            source_coverage[stem] = dict(
                all_pixels={source:float((labels == index).mean()) for index,source in enumerate(images)},
                core_pixels={source:float((labels[core] == index).mean()) if core.any() else 0.
                             for index,source in enumerate(images)},
                palette={"long.jpg":"red","mid.jpg":"green","close.jpg":"blue","uncovered":"black"})
            Image.fromarray(fused).save(preview/f"{stem}.png")
            Image.fromarray(original).save(preview/f"{stem}_long_only.png")
            Image.fromarray(mid_render).save(preview/f"{stem}_long_mid.png")
            Image.fromarray((np.isfinite(rendered_depth)*255).astype(np.uint8)).save(preview/f"{stem}_coverage.png")
            np.save(preview/f"{stem}_depth.npy",rendered_depth)
            reference = Image.fromarray(images[name]).resize((view_hw[1],view_hw[0]),Image.Resampling.LANCZOS)
            panels = [reference,Image.fromarray(original),Image.fromarray(mid_render),Image.fromarray(fused)]
            comparison = Image.new("RGB",(4*view_hw[1],view_hw[0]+24))
            draw = ImageDraw.Draw(comparison)
            for i,(label,panel) in enumerate(zip(["input","long only","long + mid","long + mid + close"],panels)):
                comparison.paste(panel,(i*view_hw[1],24))
                draw.text((i*view_hw[1]+4,5),label,fill="white")
            comparison.save(preview/f"{stem}_compare.png")
            coverage[stem] = float(np.isfinite(rendered_depth).mean())
        # Fixed long-aspect canvas; never upscale a smaller close/mid input.
        video_hw = fit_video_hw([image.shape[:2] for image in images.values()])
        video_ks = np.stack([resize_intrinsics(k,images[name].shape[:2],video_hw)
                             for name,k in zip(images,pixel_ks)])
        video_ks = extend_zoom_endpoint(video_ks,video_hw)
        if frame_count < 2 or VIDEO_SLOWDOWN <= 0:
            raise ValueError("Video requires at least two baseline frames and positive slowdown")
        video_frames = max(2,int(round((frame_count-1)*VIDEO_SLOWDOWN))+1)
        save_zoom_video(points,colors,cameras,video_ks,video_hw,output_dir/"long_to_close.mp4",video_frames,
                        renderer=renderers[2])
    finally:
        for renderer in renderers:
            renderer.close()
    stats.update(status="ok",render_backend="torch_scatter",render_device=actual_render_device,infer_gs=False,input_names=list(images),depth_hw=list(model_hw),native_depth_hw=list(hw),alignment=alignment,
                 input_hw={name:list(image.shape[:2]) for name,image in images.items()},
                 replacement_depth_tolerance=REPLACEMENT_DEPTH_TOLERANCE,
                 replacement_feather_fraction=FEATHER_FRACTION,
                 point_size_mode="world_radius_projected_by_focal_over_depth",world_radius_scale=WORLD_RADIUS_SCALE,
                 point_radius_px_bounds=[MIN_PIXEL_RADIUS,MAX_PIXEL_RADIUS],
                 render_hw={name:list(render_hws[name]) for name in images},
                 lighting_alignment=lighting_stats,close_depth_alignment=close_depth_stats,
                 video_end_zoom=VIDEO_END_ZOOM,
                 video_focus_close_uv=[images["close.jpg"].shape[1]/2,images["close.jpg"].shape[0]/2],
                 video_zoom_center_uv=[video_hw[1]/2,video_hw[0]/2],
                 video_hw=list(video_hw),video_frames=video_frames,video_fps=24,video_slowdown=VIDEO_SLOWDOWN,
                 extrinsics=cameras.tolist(),intrinsics_native=pixel_ks.tolist(),
                 intrinsics_render=render_ks.tolist(),coverage=coverage,preview_sources=source_coverage,
                 intrinsic_model=np.asarray(prediction.intrinsics[0]).tolist(),
                 depth_units="DA3 predicted depth and extrinsics, without Gaussian scale conversion")
    with open(output_dir/"pointcloud_stats.json","w",encoding="utf-8") as file:
        json.dump(stats,file,indent=2)
    return stats
