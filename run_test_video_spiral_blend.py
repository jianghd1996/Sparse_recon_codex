"""Phase-aligned long/mid/close videos -> forward-orbit zoom in, then zoom out."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent/'DA3/src'))
from depth_anything_3.utils.video_spiral_blend import run_spiral_case


if __name__ == '__main__':
    json_str = '''{
        "fps":null,
        "frames_per_segment":null,
        "feather_fraction":0.08,
        "match_interval":8,
        "match_max_side":960,
        "max_hold_frames":3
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
