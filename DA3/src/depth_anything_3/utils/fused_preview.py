"""Original-camera still renders of the exact unoptimized fused Gaussians."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _rasterize_camera(gaussians, extrinsic, intrinsic, image_hw):
    import torch
    from gsplat import rasterization

    device = gaussians.means.device
    view = np.eye(4, dtype=np.float32)
    view[:3, :4] = extrinsic[:3, :4]
    height, width = image_hw
    bands = gaussians.harmonics.shape[-1]
    with torch.no_grad():
        color, alpha, _ = rasterization(
            means=gaussians.means[0].detach().float().contiguous(),
            scales=gaussians.scales[0].detach().float().contiguous(),
            quats=gaussians.rotations[0].detach().float().contiguous(),
            # Match finite-logit PLY decoding, without the old renderer's 5x boost.
            opacities=gaussians.opacities[0].detach().float().reshape(-1).clamp(1e-6, 1-1e-6),
            colors=gaussians.harmonics[0].detach().float().permute(0, 2, 1).contiguous(),
            viewmats=torch.as_tensor(view, device=device, dtype=torch.float32).unsqueeze(0),
            Ks=torch.as_tensor(intrinsic, device=device, dtype=torch.float32).unsqueeze(0),
            # None is gsplat's black background and avoids packed-background
            # shape inconsistencies in older CUDA wrappers.
            backgrounds=None,
            width=width, height=height, render_mode="RGB",
            # Match DA3's existing working single-camera rendering path.
            sh_degree=int(np.sqrt(bands)) - 1, packed=False,
        )
    return (color[0].detach().float().cpu().numpy(),
            alpha[0].detach().float().cpu().numpy())


def render_fused_previews(before, after, cameras, intrinsics, image_paths,
                          image_hw, scale_factor, output_dir, rasterize=None):
    """No trajectory, diffusion or optimization; two raw Gaussian renders per input camera."""
    rasterize = _rasterize_camera if rasterize is None else rasterize
    # Densification intentionally adds points; retain the coarse scene for comparison.
    paths = sorted(image_paths, key=lambda path: Path(path).name)
    if len(paths) not in (2,3) or len(cameras) != len(paths) or len(intrinsics) != len(paths):
        raise ValueError("Expected matching input images and lens cameras for previews")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    extrinsics = np.asarray(cameras, dtype=np.float32).copy()
    if scale_factor is not None:
        extrinsics[:, :3, 3] /= scale_factor
    means = after.means.detach().float().cpu().numpy().reshape(-1, 3)
    opacity = after.opacities.detach().float().cpu().numpy().reshape(-1)
    height, width = map(int, image_hw)
    report = dict(gaussian_count_before=before.means.shape[1],
                  gaussian_count_after=after.means.shape[1], image_hw=[height, width],
                  opacity_boost=1, pruning=False, views={})
    def image(array):
        return Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8))
    for path, extrinsic, intrinsic in zip(paths, extrinsics, intrinsics):
        name = Path(path).stem
        original, original_alpha = rasterize(before, extrinsic, intrinsic, (height, width))
        fused, fused_alpha = rasterize(after, extrinsic, intrinsic, (height, width))
        if original.shape != (height, width, 3) or fused.shape != original.shape:
            raise ValueError(f"Unexpected render image shape for {name}")
        original_alpha = np.asarray(original_alpha).reshape(height, width)
        fused_alpha = np.asarray(fused_alpha).reshape(height, width)
        image(original).save(output_dir / f"{name}_before.png")
        image(fused).save(output_dir / f"{name}.png")
        image(fused_alpha).save(output_dir / f"{name}_alpha.png")
        with Image.open(path) as reference:
            reference = reference.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        comparison = Image.new("RGB", (3 * width, height + 24))
        for i, (label, panel) in enumerate([
            ("input", reference), ("DA3 before fusion", image(original)), ("projected colors", image(fused))
        ]):
            comparison.paste(panel, (i * width, 24))
            ImageDraw.Draw(comparison).text((i * width + 5, 5), label, fill="white")
        comparison.save(output_dir / f"{name}_compare.png")
        camera_points = means @ extrinsic[:, :3].T + extrinsic[:, 3]
        projected = camera_points @ intrinsic.T
        uv = projected[:, :2] / np.maximum(projected[:, 2:3], 1e-8)
        visible = ((camera_points[:, 2] > 0) & np.isfinite(uv).all(1) &
                   (uv[:, 0] >= 0) & (uv[:, 0] < width) &
                   (uv[:, 1] >= 0) & (uv[:, 1] < height))
        report["views"][name] = dict(
            projected_centers_in_frame=int(visible.sum()),
            opacity_median=float(np.median(opacity[visible])) if visible.any() else None,
            opacity_below_0_01_fraction=float((opacity[visible] < .01).mean()) if visible.any() else None,
            alpha_mean=float(fused_alpha.mean()),
            alpha_above_0_5_fraction=float((fused_alpha > .5).mean()),
            alpha_max_abs_difference=float(np.max(abs(original_alpha - fused_alpha))),
            extrinsic_world=extrinsic.tolist(), intrinsic=intrinsic.tolist(),
        )
    with open(output_dir / "preview_stats.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    return report


def long_to_close_path(cameras, intrinsics, image_names, frame_count=81, end_name="close.jpg"):
    """Interpolate original lens cameras, including focal lengths / principal points."""
    from scipy.spatial.transform import Rotation, Slerp

    if frame_count < 2:
        raise ValueError("Video requires at least two frames")
    names = [Path(path).name for path in image_names]
    first, last = names.index("long.jpg"), names.index(end_name)
    a, b = np.asarray(cameras[first])[:3,:4], np.asarray(cameras[last])[:3,:4]
    times = np.linspace(0,1,frame_count)
    c2w = Slerp([0,1], Rotation.from_matrix(np.stack([a[:,:3].T,b[:,:3].T])))(times).as_matrix()
    centers = (1-times[:,None])*(-a[:,:3].T@a[:,3]) + times[:,None]*(-b[:,:3].T@b[:,3])
    rotations = c2w.transpose(0,2,1)
    poses = np.concatenate([rotations, -np.einsum("nij,nj->ni",rotations,centers)[...,None]], axis=2)
    ks = ((1-times[:,None,None])*intrinsics[first] + times[:,None,None]*intrinsics[last])
    poses[0], poses[-1] = a,b
    return poses, ks


def render_long_to_close_video(gaussians, cameras, intrinsics, image_paths, image_hw,
                               scale_factor, output_path, frame_count=81, fps=24,
                               rasterize=None, end_name="close.jpg"):
    """Stream a pure Gaussian zoom render to MP4; never invoke video diffusion."""
    import cv2

    rasterize = _rasterize_camera if rasterize is None else rasterize
    paths = sorted(image_paths, key=lambda path: Path(path).name)
    world = np.asarray(cameras, dtype=np.float32).copy()
    if scale_factor is not None:
        world[:,:3,3] /= scale_factor
    poses, ks = long_to_close_path(world, np.asarray(intrinsics), paths, frame_count, end_name)
    height, width = map(int,image_hw)
    # mp4v expects even dimensions. Keep calibrated pixels intact and pad only if needed.
    out_w, out_h = width + width%2, height + height%2
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    writer = cv2.VideoWriter(str(output_path),cv2.VideoWriter_fourcc(*"mp4v"),fps,(out_w,out_h))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Cannot open Gaussian preview video: {output_path}")
    try:
        for frame_id,(pose,k) in enumerate(zip(poses,ks)):
            color,_ = rasterize(gaussians,pose,k,(height,width))
            rgb = np.rint(np.clip(color,0,1)*255).astype(np.uint8)
            if rgb.shape != (height,width,3):
                raise ValueError(f"Unexpected Gaussian video frame: {rgb.shape}")
            frame = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            if (out_h,out_w) != (height,width):
                frame = cv2.copyMakeBorder(frame,0,out_h-height,0,out_w-width,cv2.BORDER_CONSTANT)
            writer.write(frame)
            if frame_id == 0 or (frame_id+1)%10 == 0 or frame_id+1 == frame_count:
                print(f"[Gaussian long-to-{Path(end_name).stem}] {frame_id+1}/{frame_count} frames",flush=True)
    finally:
        writer.release()
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Empty Gaussian preview video: {output_path}")
    with open(output_path.with_suffix(".json"),"w",encoding="utf-8") as file:
        json.dump(dict(frame_count=frame_count,fps=fps,image_hw=[height,width],
                       extrinsics_world=poses.tolist(),intrinsics=ks.tolist()),file,indent=2)
    return str(output_path)
