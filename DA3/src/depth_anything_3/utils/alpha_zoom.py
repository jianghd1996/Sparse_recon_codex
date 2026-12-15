"""Same-center three-lens image warping and feathered alpha zoom (no learned model).

A basic image-domain blend inspired by hybrid camera fusion, not a reproduction
of the paper's PWC-Net, Fusion UNet, or learned uncertainty/defocus handling.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .color_alignment import to_linear, to_srgb

ALPHA_FEATHER_FRACTION = .08
ALPHA_MASK_SIGMA_FRACTION = .01
LENS_NAMES = ("long.jpg","mid.jpg","close.jpg")


def camera_center(extrinsic):
    return -np.linalg.solve(extrinsic[:,:3],extrinsic[:,3])


class AlphaZoomRenderer:
    def __init__(self, images, cameras, intrinsics, feather=ALPHA_FEATHER_FRACTION):
        if tuple(images) != LENS_NAMES:
            raise ValueError("Expected ordered long.jpg, mid.jpg, close.jpg images")
        self.cameras = np.asarray(cameras,dtype=np.float64)
        self.intrinsics = np.asarray(intrinsics,dtype=np.float64)
        if self.cameras.shape != (3,3,4) or self.intrinsics.shape != (3,3,3):
            raise ValueError("Expected three calibrated camera matrices")
        centers = np.stack([camera_center(e) for e in self.cameras])
        if not np.allclose(centers,centers[0],atol=1e-5,rtol=0):
            raise ValueError("Homography alpha zoom requires same-center cameras; translation needs depth reprojection")
        if not np.isfinite(feather) or not 0 <= feather < .5:
            raise ValueError("Feather fraction must be between 0 and 0.5")
        self.center = centers[0]
        self.pyramids = []
        self.image_hws = []
        self.grid_cache = {}
        for index,image in enumerate(images.values()):
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("Expected uint8 RGB images")
            h,w = image.shape[:2]
            self.image_hws.append((h,w))
            mask = np.ones((h,w),np.float32)
            if index and feather > 0:
                y,x = np.indices((h,w),dtype=np.float32)
                edge = np.minimum.reduce([x,w-1-x,y,h-1-y])
                weight = np.clip(edge/max(1.,feather*min(h,w)),0,1)
                mask = weight*weight*(3-2*weight)
                # Smooth transitions without allowing the mask outside its source FOV.
                sigma = max(.5,ALPHA_MASK_SIGMA_FRACTION*min(h,w))
                mask = cv2.GaussianBlur(mask,(0,0),sigma)
                mask[[0,-1],:] = 0
                mask[:,[0,-1]] = 0
            linear = to_linear(image)
            premultiplied = linear*mask[:,:,None]
            levels = [(premultiplied,mask)]
            while min(levels[-1][1].shape) >= 16:
                rgb,alpha = levels[-1]
                levels.append((cv2.pyrDown(rgb),cv2.pyrDown(alpha)))
            self.pyramids.append(levels)

    def render(self, extrinsic, intrinsic, image_hw):
        e,k = np.asarray(extrinsic,dtype=np.float64),np.asarray(intrinsic,dtype=np.float64)
        if not np.allclose(camera_center(e),self.center,atol=1e-5,rtol=0):
            raise ValueError("Alpha zoom target must share the source optical center")
        h,w = map(int,image_hw)
        if min(h,w) < 1:
            raise ValueError("Render dimensions must be positive")
        if (h,w) not in self.grid_cache:
            y,x = np.indices((h,w),dtype=np.float32)
            self.grid_cache[h,w] = (x,y)
        x,y = self.grid_cache[h,w]
        color = np.zeros((h,w,3),np.float32)
        weights = np.zeros((h,w,3),np.float32)
        for index,(source_e,source_k,levels,(sh,sw)) in enumerate(zip(
                self.cameras,self.intrinsics,self.pyramids,self.image_hws)):
            # Backward mapping: one target pixel -> one sample in the original photo.
            mapping = source_k@source_e[:,:3]@np.linalg.inv(e[:,:3])@np.linalg.inv(k)
            denominator = mapping[2,0]*x+mapping[2,1]*y+mapping[2,2]
            forward = np.isfinite(denominator)&(denominator > 1e-8)
            u,v = np.full((h,w),-1.,np.float32),np.full((h,w),-1.,np.float32)
            np.divide(mapping[0,0]*x+mapping[0,1]*y+mapping[0,2],denominator,out=u,where=forward)
            np.divide(mapping[1,0]*x+mapping[1,1]*y+mapping[1,2],denominator,out=v,where=forward)
            valid = forward&np.isfinite(u)&np.isfinite(v)&(u >= -1e-4)&(u <= sw-1+1e-4)&(v >= -1e-4)&(v <= sh-1+1e-4)
            # Choose a texture mip when shrinking; native pixels remain used near close.
            p = np.array([w/2,h/2,1.])
            q = mapping@p
            jacobian = (mapping[:2,:2]*q[2]-q[:2,None]*mapping[2,:2])/max(q[2]**2,1e-12)
            shrink = np.sqrt(abs(np.linalg.det(jacobian)))
            level = min(len(levels)-1,max(0,int(np.floor(np.log2(max(shrink,1.))))))
            rgb,mask = levels[level]
            scale = float(2**level)
            # Tiny numerical roundoff at identity maps must not create black borders.
            map_x = np.clip(u,0,sw-1).astype(np.float32)/scale
            map_y = np.clip(v,0,sh-1).astype(np.float32)/scale
            warped = cv2.remap(rgb,map_x,map_y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            alpha = cv2.remap(mask,map_x,map_y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            alpha = np.clip(alpha,0,1)*valid
            warped *= valid[:,:,None]
            color = warped+color*(1-alpha[:,:,None])
            weights *= 1-alpha[:,:,None]
            weights[:,:,index] += alpha
        coverage = weights.sum(2)
        np.divide(color,coverage[:,:,None],out=color,where=coverage[:,:,None] > 1e-8)
        np.divide(weights,coverage[:,:,None],out=weights,where=coverage[:,:,None] > 1e-8)
        return to_srgb(color),weights,coverage > 1e-8


def save_alpha_zoom_video(images, cameras, native_intrinsics, path_intrinsics, image_hw,
                          path, frame_count=161, fps=24, sample_dir=None, sample_count=40):
    from .depth_pointcloud import zoom_path
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be positive")
    h,w = map(int,image_hw)
    poses,ks = zoom_path(cameras,path_intrinsics,frame_count)
    renderer = AlphaZoomRenderer(images,cameras,native_intrinsics)
    sample_indices = []
    if sample_dir is not None:
        if sample_count < 1:
            raise ValueError("Sample count must be positive")
        sample_dir = Path(sample_dir)
        sample_dir.mkdir(parents=True,exist_ok=True)
        sample_indices = np.linspace(0,frame_count-1,min(sample_count,frame_count),dtype=int).tolist()
    sample_set = set(sample_indices)
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    preview = path.parent/"alpha_preview"
    preview.mkdir(exist_ok=True)
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w+w%2,h+h%2))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Cannot open alpha zoom video: {path}")
    snapshots = [(0,"start"),(frame_count//2,"middle"),(frame_count-1,"end")]
    render_seconds,encode_seconds = 0.,0.
    coverages = []
    try:
        for index,(e,k) in enumerate(zip(poses,ks)):
            start = time.perf_counter()
            rgb,weights,valid = renderer.render(e,k,(h,w))
            render_seconds += time.perf_counter()-start
            coverages.append(float(valid.mean()))
            if index in sample_set:
                Image.fromarray(rgb).save(sample_dir/f"alpha_{index:06d}.png")
            for snapshot_index,name in snapshots:
                if index == snapshot_index:
                    Image.fromarray(rgb).save(preview/f"{name}.png")
                    # RGB channels show the final long/mid/close weights, respectively.
                    Image.fromarray(np.rint(weights*255).clip(0,255).astype(np.uint8)).save(preview/f"{name}_weights.png")
            start = time.perf_counter()
            bgr = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            if h%2 or w%2:
                bgr = cv2.copyMakeBorder(bgr,0,h%2,0,w%2,cv2.BORDER_CONSTANT)
            writer.write(bgr)
            encode_seconds += time.perf_counter()-start
            if index == 0 or (index+1)%20 == 0 or index+1 == frame_count:
                print(f"[Alpha zoom] {index+1}/{frame_count}",flush=True)
    finally:
        start = time.perf_counter()
        writer.release()
        encode_seconds += time.perf_counter()-start
    if not path.is_file() or not path.stat().st_size:
        raise RuntimeError(f"Empty alpha zoom video: {path}")
    stats = dict(mode="same_center_image_alpha",input_names=list(images),frame_count=frame_count,fps=fps,
                 render_hw=[h,w],encoded_hw=[h+h%2,w+w%2],
                 feather_fraction=ALPHA_FEATHER_FRACTION,mask_sigma_fraction=ALPHA_MASK_SIGMA_FRACTION,
                 color_space="linear RGB blending; no exposure/color correction",mip_filtering=True,
                 blend_order=list(images),weights_rgb=["long","mid","close"],
                 learned_fusion=False,optical_flow=False,depth_reprojection=False,
                 render_backend="opencv_cpu",render_seconds=render_seconds,encode_seconds=encode_seconds,
                 coverage=coverages,extrinsics=poses.tolist(),intrinsics=ks.tolist(),
                 sample_indices=sample_indices,
                 sampled_images=[f"alpha_{index:06d}.png" for index in sample_indices])
    with open(path.with_suffix(".json"),"w",encoding="utf-8") as file:
        json.dump(stats,file,indent=2)
    print(f"[Alpha zoom] saved {path}; render={render_seconds:.2f}s; encode={encode_seconds:.2f}s",flush=True)
    return stats
