"""Render only three-photo alpha zoom using an existing camera calibration.

python run_alpha_blending.py --image-dir /case/image_icc \
    --camera-stats /case/depth_pointcloud/pointcloud_stats.json

Use the SAME preprocessed images used in the point-cloud run. No DA3/GPU model is
loaded; the camera statistics supply the previously matched intrinsics and poses.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/"DA3/src"))
from depth_anything_3.utils.alpha_zoom import LENS_NAMES,save_alpha_zoom_video
from depth_anything_3.utils.depth_pointcloud import fit_video_hw,extend_zoom_endpoint
from depth_anything_3.utils.long_geometry import load_rgb,resize_intrinsics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir",type=Path,required=True)
    parser.add_argument("--camera-stats",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--frames",type=int)
    parser.add_argument("--fps",type=float)
    args = parser.parse_args()
    with open(args.camera_stats,encoding="utf-8") as file:
        stats = json.load(file)
    names = stats["input_names"]
    if len(names) != 3 or set(names) != set(LENS_NAMES):
        raise ValueError("Camera statistics must contain the three named lens images")
    ids = [names.index(name) for name in LENS_NAMES]
    cameras = np.asarray(stats["extrinsics"],dtype=np.float64)[ids]
    ks = np.asarray(stats["intrinsics_native"],dtype=np.float64)[ids]
    images = {name:load_rgb(args.image_dir/name) for name in LENS_NAMES}
    for i,(name,image) in enumerate(images.items()):
        old_hw = stats["input_hw"][name]
        new_hw = image.shape[:2]
        if abs(old_hw[1]/old_hw[0]-new_hw[1]/new_hw[0]) > .005:
            raise ValueError(f"{name} aspect ratio differs from calibrated input; use the original preprocessed images")
        ks[i] = resize_intrinsics(ks[i],old_hw,new_hw)
    hw = fit_video_hw([image.shape[:2] for image in images.values()])
    video_ks = np.stack([resize_intrinsics(k,image.shape[:2],hw)
                         for k,image in zip(ks,images.values())])
    video_ks = extend_zoom_endpoint(video_ks,hw,factor=stats.get("video_end_zoom",1.25))
    save_alpha_zoom_video(images,cameras,ks,video_ks,hw,
                          args.output or args.camera_stats.parent/"long_to_close_alpha.mp4",
                          frame_count=args.frames if args.frames is not None else stats.get("video_frames",161),
                          fps=args.fps if args.fps is not None else stats.get("video_fps",24))


if __name__ == "__main__":
    main()
