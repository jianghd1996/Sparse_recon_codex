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


def render_from_stats(image_dir, camera_stats, output=None, frames=None, fps=None):
    image_dir,camera_stats = Path(image_dir),Path(camera_stats)
    with open(camera_stats,encoding="utf-8") as file:
        stats = json.load(file)
    names = stats["input_names"]
    if len(names) != 3 or set(names) != set(LENS_NAMES):
        raise ValueError("Camera statistics must contain the three named lens images")
    ids = [names.index(name) for name in LENS_NAMES]
    cameras = np.asarray(stats["extrinsics"],dtype=np.float64)[ids]
    ks = np.asarray(stats["intrinsics_native"],dtype=np.float64)[ids]
    images = {name:load_rgb(image_dir/name) for name in LENS_NAMES}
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
    return save_alpha_zoom_video(images,cameras,ks,video_ks,hw,
                          output or camera_stats.parent/"long_to_close_alpha.mp4",
                          frame_count=frames if frames is not None else stats.get("video_frames",161),
                          fps=fps if fps is not None else stats.get("video_fps",24))


def find_image_dir(case_dir, stats, image_subdir=None):
    case_dir = Path(case_dir)
    if image_subdir is not None:
        candidates = [case_dir/image_subdir]
    else:
        paths = stats.get("input_image_paths",{})
        recorded = [Path(paths[name]) for name in LENS_NAMES if name in paths]
        # Prefer a relocated copy inside the current case over stale absolute paths.
        candidates = [case_dir/recorded[0].parent.name] if recorded else []
        if len(recorded) == 3 and len({p.parent for p in recorded}) == 1:
            candidates.append(recorded[0].parent)
        candidates += [case_dir/name for name in ["image_icc","image_three_lens","image"]]
    for directory in candidates:
        if all((directory/name).is_file() for name in LENS_NAMES):
            return directory
    raise FileNotFoundError(f"Cannot find long.jpg/mid.jpg/close.jpg in {case_dir}; set image_subdir")


def run_batch(work_dir, run_list=None, skip_list=None, image_subdir=None, frames=None, fps=None):
    work_dir = Path(work_dir)
    if not work_dir.is_dir():
        raise FileNotFoundError(work_dir)
    results = []
    for case in sorted(work_dir.iterdir()):
        if not case.is_dir() or case.name.startswith('.'):
            continue
        if run_list and case.name not in run_list:
            continue
        if skip_list and case.name in skip_list:
            continue
        camera_stats = case/"depth_pointcloud"/"pointcloud_stats.json"
        if not camera_stats.is_file():
            print(f"[Alpha batch] skip {case.name}: no cached camera statistics",flush=True)
            results.append(dict(case=case.name,status="skipped",reason="no cached camera statistics"))
            continue
        try:
            with open(camera_stats,encoding="utf-8") as file:
                stats = json.load(file)
            image_dir = find_image_dir(case,stats,image_subdir)
            print(f"[Alpha batch] process {case.name}; images={image_dir}",flush=True)
            render_from_stats(image_dir,camera_stats,frames=frames,fps=fps)
            results.append(dict(case=case.name,status="ok"))
        except Exception as error:
            print(f"[Alpha batch] failed {case.name}: {error}",flush=True)
            results.append(dict(case=case.name,status="failed",error=str(error)))
    print(f"[Alpha batch summary] {results}",flush=True)
    return results


def main(work_dir, run_list=None, skip_list=None, image_subdir=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir",type=Path)
    parser.add_argument("--camera-stats",type=Path)
    parser.add_argument("--work-dir",type=Path,help="Batch root; otherwise use work_dir below")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--frames",type=int)
    parser.add_argument("--fps",type=float)
    args = parser.parse_args()
    if args.image_dir is not None or args.camera_stats is not None:
        if args.image_dir is None or args.camera_stats is None:
            parser.error("Single-case mode requires both --image-dir and --camera-stats")
        if args.work_dir is not None:
            parser.error("Choose either single-case arguments or --work-dir")
        render_from_stats(args.image_dir,args.camera_stats,args.output,args.frames,args.fps)
    else:
        if args.output is not None:
            parser.error("--output is only available in single-case mode")
        results = run_batch(args.work_dir or work_dir,run_list,skip_list,image_subdir,args.frames,args.fps)
        if any(result["status"] == "failed" for result in results):
            raise SystemExit(1)


if __name__ == "__main__":
    work_dir = "/mnt/DataPart/PrivateSpace/jianghongda/data/00_1209_long_mid_short/"
    run_list = []  # empty: process every case; e.g. ["car"] limits the selection
    skip_list = []
    image_subdir = None  # auto: recorded path, image_icc, image_three_lens, image
    main(work_dir,run_list,skip_list,image_subdir)
