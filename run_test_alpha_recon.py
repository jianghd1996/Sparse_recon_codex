"""Batch experiment: alpha video -> multi-frame DA3 -> 3DGS reconstruction."""
import json
import os
from pathlib import Path

# This is a single-GPU pipeline. GPU 7 is unavailable on the server; default to
# physical GPU 2. Establish visibility BEFORE any torch import.
# An explicit shell mask (e.g. CUDA_VISIBLE_DEVICES=4) is preserved unchanged.
os.environ.setdefault('CUDA_VISIBLE_DEVICES','2')

from pipeline_service_alpha_recon import SparseRecon


if __name__ == '__main__':
    json_str = '''{
        "sample_count":40,
        "video_length":161,
        "video_fps":24,
        "include_input_images":true,
        "da3_process_res":540,
        "max_init_points":300000,
        "run_3dgs_iter":true,
        "device":"cuda:0"
    }'''
    recon = SparseRecon(json.loads(json_str))
    recon.prepare_device()  # fail once before spending time on any alpha video
    work_dir = '/mnt/DataPart/PrivateSpace/jianghongda/data/00_1209_long_mid_short/'
    run_list = os.listdir(work_dir)
    run_list = []
    skip_list = []
    failures = []
    for item in sorted(os.listdir(work_dir)):
        if run_list and item not in run_list:
            continue
        if item in skip_list or item.startswith('.'):
            continue
        data_dir = Path(work_dir)/item
        if not data_dir.is_dir() or not (data_dir/'image').is_dir():
            continue
        print(f'process {data_dir}',flush=True)
        try:
            recon(work_dir=data_dir,export_dir=data_dir/'export_alpha_reconstruction',mode='scene')
        except Exception as error:
            print(f'[Alpha recon failed] {item}: {error}',flush=True)
            failures.append(item)
    if failures:
        raise SystemExit(f'Failed cases: {failures}; see alpha_reconstruction/run_report.json')
