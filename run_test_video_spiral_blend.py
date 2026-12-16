"""Phase-aligned lens video zoom with coverage-adaptive detail blending."""
import json
import os
from pathlib import Path
import sys

# Single-GPU composition on physical GPU 6; preserve an explicit shell mask.
os.environ.setdefault('CUDA_VISIBLE_DEVICES','6')

sys.path.insert(0,str(Path(__file__).resolve().parent/'DA3/src'))
from depth_anything_3.utils.video_spiral_blend import run_spiral_case


if __name__ == '__main__':
    json_str = '''{
        "enable_zoom":true,
        "zoom_adaptive_blend":true,
        "zoom_blend_start_coverage":0.2,
        "zoom_blend_full_coverage":0.95,
        "zoom_alpha_max_step":0.04,
        "print_frame_matches":false,
        "detail_border_trim":0.08,
        "border_trim_transition_frames":8,
        "fps":null,
        "frames_per_segment":null,
        "feather_fraction":0.08,
        "match_interval":1,
        "close_alignment_model":"similarity",
        "match_max_side":960,
        "max_hold_frames":1,
        "local_alignment":true,
        "flow_max_side":640,
        "flow_fb_threshold":1.5,
        "flow_max_shift":24.0,
        "trajectory_smoothing":2.0,
        "alignment_smoothing":1.0,
        "mid_alignment_smoothing":1.0,
        "alignment_max_step":0.0,
        "alignment_outlier_threshold":0.08,
        "alignment_max_gap":3,
        "local_temporal_alpha":0.65,
        "mid_local_temporal_alpha":0.65,
        "local_temporal_max_step":4.0,
        "close_refine_composite":true,
        "blend_device":"cuda:0"
    }'''
    settings = json.loads(json_str)
    work_dir = '/mnt/DataPart/PrivateSpace/jianghongda/data/00_1216_sharp_blending/'
    run_list = os.listdir(work_dir)
    run_list = []
    skip_list = []
    failures = []
    for item in sorted(os.listdir(work_dir)):
        if run_list and item not in run_list:
            continue
        if item in skip_list or item.startswith('.'):
            continue
        case = Path(work_dir)/item
        if not case.is_dir() or not any((case/f'{name}.mp4').is_file() for name in ['long','mid','close']):
            continue
        try:
            report = run_spiral_case(case,settings)
            print(f'[Spiral blend done] {item}: {report["outputs"]}',flush=True)
        except Exception as error:
            print(f'[Spiral blend failed] {item}: {error}',flush=True)
            failures.append(item)
    if failures:
        raise SystemExit(f'Failed cases: {failures}; see spiral_blending/run_report.json')
