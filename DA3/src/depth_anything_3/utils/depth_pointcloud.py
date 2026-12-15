"""DA3 depth -> pixel-colored XYZRGB -> CPU Z-buffer previews; no Gaussians."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation, Slerp

from .long_geometry import (load_rgb, resize_intrinsics, project, match_lens,
                           select_lens_images, _sample, FEATHER_FRACTION)

MAX_MID_POINTS = 1_000_000
MAX_RELATIVE_DEPTH_JUMP = 0.05
POINT_RADIUS = 1  # render only: radius 1 covers a 3x3 pixel footprint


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


def _feather(uv, hw):
    h,w = hw
    edge = np.minimum.reduce([uv[:,0],w-1-uv[:,0],uv[:,1],h-1-uv[:,1]])
    weight = np.clip(edge/max(1,FEATHER_FRACTION*min(h,w)),0,1)
    weight = np.nan_to_num(weight,nan=0.)
    return weight*weight*(3-2*weight)


def build_cloud(depth, long_k, cameras, pixel_ks, images):
    """Return long-only and long+mid colored clouds; all geometry comes from depth."""
    depth = np.asarray(depth,dtype=np.float64)
    h,w = depth.shape
    y,x = np.indices((h,w))
    grid = np.column_stack([x.ravel(),y.ravel()])
    valid = np.isfinite(depth.ravel()) & (depth.ravel() > 0)
    uv = grid[valid]
    if not len(uv):
        raise ValueError("DA3 has no finite positive depth pixels")
    points = unproject(uv,depth.ravel()[valid],long_k,cameras[0])
    long_hw = images["long.jpg"].shape[:2]
    source_uv = uv * [long_hw[1]/w,long_hw[0]/h]
    long_colors = _sample(images["long.jpg"],source_uv)
    fused_colors = long_colors.copy()
    target_uv,z = project(points,cameras[1],pixel_ks[1])
    mh,mw = images["mid.jpg"].shape[:2]
    visible = (np.isfinite(target_uv).all(1) & (z > 0) &
               (target_uv[:,0] >= 0) & (target_uv[:,0] <= mw-1) &
               (target_uv[:,1] >= 0) & (target_uv[:,1] <= mh-1))
    ids = np.flatnonzero(visible)
    weight = _feather(target_uv[ids],(mh,mw))[:,None]
    fused_colors[ids] = ((1-weight)*long_colors[ids] +
                         weight*_sample(images["mid.jpg"],target_uv[ids]))
    # Denser mid pixels reference the same long depth surface through a homography.
    step = max(1,int(np.ceil(np.sqrt(mh*mw/MAX_MID_POINTS))))
    yy,xx = np.meshgrid(np.arange(step/2-.5,mh-1,step),
                        np.arange(step/2-.5,mw-1,step),indexing="ij")
    mid_uv = np.column_stack([xx.ravel(),yy.ravel()])
    mapping = long_k @ cameras[0,:,:3] @ cameras[1,:,:3].T @ np.linalg.inv(pixel_ks[1])
    mapped = np.column_stack([mid_uv,np.ones(len(mid_uv))]) @ mapping.T
    forward = np.isfinite(mapped).all(1) & (mapped[:,2] > 1e-8)
    source = np.full((len(mid_uv),2),np.nan)
    source[forward] = mapped[forward,:2]/mapped[forward,2:3]
    valid_mid,mid_z = sample_surface(depth,source)
    mid_uv,source = mid_uv[valid_mid],source[valid_mid]
    mid_points = unproject(source,mid_z,long_k,cameras[0])
    mid_color = _sample(images["mid.jpg"],mid_uv)
    source_rgb = _sample(images["long.jpg"],source*[long_hw[1]/w,long_hw[0]/h])
    weight = _feather(mid_uv,(mh,mw))[:,None]
    mid_color = (1-weight)*source_rgb + weight*mid_color
    # Keeping coarse samples is harmless with a nearest-depth Z-buffer: no alpha layers.
    fused_points = np.concatenate([points,mid_points]).astype(np.float32)
    colors = np.rint(np.clip(np.concatenate([fused_colors,mid_color]),0,1)*255).astype(np.uint8)
    original_colors = np.rint(np.clip(long_colors,0,1)*255).astype(np.uint8)
    stats = dict(long_points=len(points),mid_points=len(mid_points),total_points=len(fused_points),
                 invalid_long_depth=int((~valid).sum()),mid_sample_step=step,
                 rejected_mid_samples=int((~valid_mid).sum()),point_radius=POINT_RADIUS)
    return points.astype(np.float32),original_colors,fused_points,colors,stats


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


def zoom_path(cameras, intrinsics, frame_count):
    if frame_count < 2:
        raise ValueError("At least two zoom frames are required")
    a,b = cameras
    t = np.linspace(0,1,frame_count)
    c2w = Slerp([0,1],Rotation.from_matrix(np.stack([a[:,:3].T,b[:,:3].T])))(t).as_matrix()
    centers = (1-t[:,None])*(-a[:,:3].T@a[:,3]) + t[:,None]*(-b[:,:3].T@b[:,3])
    r = c2w.transpose(0,2,1)
    extr = np.concatenate([r,-np.einsum("nij,nj->ni",r,centers)[...,None]],axis=2)
    ks = (1-t[:,None,None])*intrinsics[0] + t[:,None,None]*intrinsics[1]
    extr[0],extr[-1] = a,b
    return extr,ks


def save_zoom_video(points, colors, cameras, intrinsics, image_hw, path, frame_count=81, fps=24):
    h,w = map(int,image_hw)
    poses,ks = zoom_path(cameras,intrinsics,frame_count)
    path = Path(path)
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w+w%2,h+h%2))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Cannot open point-cloud video {path}")
    try:
        for i,(e,k) in enumerate(zip(poses,ks)):
            rgb,_ = render_points(points,colors,e,k,(h,w))
            frame = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            if h%2 or w%2:
                frame = cv2.copyMakeBorder(frame,0,h%2,0,w%2,cv2.BORDER_CONSTANT)
            writer.write(frame)
            if i == 0 or (i+1)%10 == 0 or i+1 == frame_count:
                print(f"[Point-cloud long-to-mid] {i+1}/{frame_count}",flush=True)
    finally:
        writer.release()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Empty point-cloud video {path}")
    with open(path.with_suffix(".json"),"w",encoding="utf-8") as file:
        json.dump(dict(fps=fps,frame_count=frame_count,extrinsics=poses.tolist(),
                       intrinsics=ks.tolist()),file,indent=2)


def run_depth_pointcloud(prediction, image_paths, output_dir, frame_count=81):
    paths = select_lens_images(image_paths)
    images = {Path(path).name:load_rgb(path) for path in paths}
    if prediction.depth.shape[0] != 1 or prediction.extrinsics.shape[0] != 1:
        raise ValueError("Expected depth prediction on long.jpg only")
    depth = np.asarray(prediction.depth[0],dtype=np.float32)
    hw = depth.shape
    long_k = np.asarray(prediction.intrinsics[0],dtype=np.float64)
    long_e = np.asarray(prediction.extrinsics[0],dtype=np.float64)[:3,:4].copy()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    # Nested DA3 scales BOTH depth and extrinsic translations. Unlike its Gaussian
    # output (created before that scaling), these must be used together directly.
    long_native_k = resize_intrinsics(long_k,hw,images["long.jpg"].shape[:2])
    try:
        mid_k,relative_r,alignment = match_lens(images["long.jpg"],images["mid.jpg"],long_native_k)
    except (ValueError,cv2.error) as error:
        with open(output_dir/"pointcloud_stats.json","w",encoding="utf-8") as file:
            json.dump(dict(status="failed",stage="mid alignment",error=str(error),
                           diagnostics=getattr(error,"diagnostics",{})),file,indent=2)
        raise
    cameras = np.stack([long_e,relative_r@long_e])
    pixel_ks = np.stack([long_native_k,mid_k])
    render_ks = np.stack([resize_intrinsics(k,images[name].shape[:2],hw)
                          for name,k in zip(images,pixel_ks)])
    baseline,baseline_rgb,points,colors,stats = build_cloud(depth,long_k,cameras,pixel_ks,images)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    save_xyzrgb(baseline,baseline_rgb,output_dir/"long_only.ply")
    save_xyzrgb(points,colors,output_dir/"long_mid.ply")
    np.save(output_dir/"long_depth.npy",depth)
    valid = np.isfinite(depth)&(depth > 0)
    low,high = np.percentile(depth[valid],[1,99])
    depth_vis = np.zeros(hw,np.uint8)
    depth_vis[valid] = (np.rint(np.clip((high-depth[valid])/max(high-low,1e-6),0,1)*255).astype(np.uint8)
                        if high > low else 255)
    Image.fromarray(depth_vis).save(output_dir/"long_depth.png")
    preview = output_dir/"preview"
    preview.mkdir(exist_ok=True)
    coverage = {}
    for name,e,k in zip(images,cameras,render_ks):
        stem = Path(name).stem
        original,_ = render_points(baseline,baseline_rgb,e,k,hw)
        fused,rendered_depth = render_points(points,colors,e,k,hw)
        Image.fromarray(fused).save(preview/f"{stem}.png")
        Image.fromarray(original).save(preview/f"{stem}_long_only.png")
        Image.fromarray((np.isfinite(rendered_depth)*255).astype(np.uint8)).save(preview/f"{stem}_coverage.png")
        np.save(preview/f"{stem}_depth.npy",rendered_depth)
        reference = Image.fromarray(images[name]).resize((hw[1],hw[0]),Image.Resampling.LANCZOS)
        panels = [reference,Image.fromarray(original),Image.fromarray(fused)]
        comparison = Image.new("RGB",(3*hw[1],hw[0]+24))
        draw = ImageDraw.Draw(comparison)
        for i,(label,panel) in enumerate(zip(["input","long depth + long RGB","long depth + mid RGB"],panels)):
            comparison.paste(panel,(i*hw[1],24))
            draw.text((i*hw[1]+4,5),label,fill="white")
        comparison.save(preview/f"{stem}_compare.png")
        coverage[stem] = float(np.isfinite(rendered_depth).mean())
    save_zoom_video(points,colors,cameras,render_ks,hw,output_dir/"long_to_mid.mp4",frame_count)
    stats.update(status="ok",infer_gs=False,input_names=list(images),depth_hw=list(hw),alignment=alignment,
                 extrinsics=cameras.tolist(),intrinsics_native=pixel_ks.tolist(),
                 intrinsics_render=render_ks.tolist(),coverage=coverage,
                 depth_units="DA3 predicted depth and extrinsics, without Gaussian scale conversion")
    with open(output_dir/"pointcloud_stats.json","w",encoding="utf-8") as file:
        json.dump(stats,file,indent=2)
    return stats
