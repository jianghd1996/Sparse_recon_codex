"""Original-photo zoom with a separate orbit clip at each focal waypoint."""
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('CUDA_VISIBLE_DEVICES','6')
sys.path.insert(0,str(Path(__file__).resolve().parent/'DA3/src'))
import cv2
import numpy as np
from run_alpha_blending import find_image_dir
from depth_anything_3.utils.long_geometry import load_rgb,resize_intrinsics
from depth_anything_3.utils.depth_pointcloud import fit_video_hw
from depth_anything_3.utils.color_alignment import to_linear,to_srgb
from depth_anything_3.utils.video_spiral_blend import VideoReader,PairAligner,FrameBlender,corners,project_quad,interpolate_quad

NAMES = ('long','mid','close')


def fit_frame(rgb,hw):
    """Fit without cropping or stretching; pad aspect differences in black."""
    h,w = hw
    scale = min(h/rgb.shape[0],w/rgb.shape[1])
    nh,nw = max(1,round(rgb.shape[0]*scale)),max(1,round(rgb.shape[1]*scale))
    out = np.zeros((h,w,3),np.uint8)
    out[(h-nh)//2:(h-nh)//2+nh,(w-nw)//2:(w-nw)//2+nw] = cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return out


def prepare_photos(case,image_subdir=None):
    cached = next((p for p in [case/'depth_pointcloud/pointcloud_stats.json',
                   case/'alpha_reconstruction/source_cameras.json'] if p.is_file()),None)
    stats = json.loads(cached.read_text()) if cached else {}
    image_dir = find_image_dir(case,stats,image_subdir)
    images = [load_rgb(image_dir/f'{name}.jpg') for name in NAMES]
    if cached:
        ids = [stats['input_names'].index(f'{name}.jpg') for name in NAMES]
        es = np.asarray(stats['extrinsics'],dtype=float)[ids]
        ks = np.asarray(stats['intrinsics_native'],dtype=float)[ids]
        centers = [-np.linalg.solve(e[:3,:3],e[:3,3]) for e in es]
        if not np.allclose(centers,centers[0],atol=1e-5,rtol=0):
            raise ValueError('Cached cameras must share an optical center')
        for i,name in enumerate(NAMES):
            old = stats['input_hw'][f'{name}.jpg']
            if abs(old[1]/old[0]-images[i].shape[1]/images[i].shape[0]) > .005:
                raise ValueError(f'{name} aspect differs from cached calibration')
            ks[i] = resize_intrinsics(ks[i],old,images[i].shape[:2])
        hs = [ks[0]@es[0,:3,:3]@np.linalg.inv(es[i,:3,:3])@np.linalg.inv(ks[i]) for i in range(3)]
        hs = [h/h[2,2] for h in hs]
        source = str(cached)
    else:
        # Original photographs only: no video-frame matching, DA3, or reconstruction.
        hs = [np.eye(3)]
        for i in [1,2]:
            pair = PairAligner(match_interval=1,max_side=1600,max_hold=0)
            h,quality = pair.update(images[i-1],images[i],0)
            if h is None:
                raise ValueError(f'Cannot align original {NAMES[i]} to {NAMES[i-1]}: {quality}')
            hs.append(hs[-1]@h)
        source = 'original-photo adjacent SIFT'
    return images,hs,source


def render_case(case_dir,video_dir,settings=None):
    cfg = dict(fps=24,zoom_seconds=4.,join_seconds=.25,blend_device='cuda:0',image_subdir=None)
    cfg.update(settings or {})
    fps = float(cfg['fps'])
    if not np.isfinite([fps,cfg['zoom_seconds'],cfg['join_seconds']]).all() or fps <= 0 or cfg['zoom_seconds'] <= 0 or cfg['join_seconds'] < 0:
        raise ValueError('Invalid frame rate or segment duration')
    case,video_dir = Path(case_dir),Path(video_dir)
    images,hs,source = prepare_photos(case,cfg['image_subdir'])
    readers = []
    writer = None
    out = case/'photo_zoom_inserts'
    out.mkdir(exist_ok=True)
    report = dict(status='running',settings=cfg,calibration=source,segments=[])
    started = time.perf_counter()
    try:
        for name in NAMES:
            readers.append(VideoReader(video_dir/f'{name}.mp4'))
        hw = fit_video_hw([im.shape[:2] for im in images]+[r.hw for r in readers])
        h,w = hw
        path = out/'photo_zoom_with_orbits.mp4'
        writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w+w%2,h+h%2))
        if not writer.isOpened():
            raise RuntimeError(f'Cannot open {path}')
        total = 0
        def write(rgb):
            nonlocal total
            bgr = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            if h%2 or w%2:
                bgr = cv2.copyMakeBorder(bgr,0,h%2,0,w%2,cv2.BORDER_CONSTANT)
            writer.write(bgr)
            total += 1
        for lens in range(3):
            start = total
            reader = readers[lens]
            count = max(2,round(reader.count/reader.fps*fps))
            join = min(round(cfg['join_seconds']*fps),(count-1)//2)
            anchor = fit_frame(images[lens],hw)
            for j in range(count):
                frame = fit_frame(reader.at_phase(j/(count-1)),hw)
                if join:
                    t = min(1.,j/join,(count-1-j)/join)
                    a = t*t*(3-2*t)
                    frame = to_srgb(to_linear(frame)*a+to_linear(anchor)*(1-a))
                write(frame)
            report['segments'].append(dict(type='orbit',lens=NAMES[lens],start=start,frames=count,source=str(reader.path)))
            print(f'[Photo zoom inserts] {case.name}: {NAMES[lens]} orbit saved',flush=True)
            if lens == 2:
                continue
            start = total
            pair_images = [images[lens],images[lens+1],images[lens+1]]
            rel = np.linalg.inv(hs[lens])@hs[lens+1]
            matrices = [np.eye(3),rel,None]
            hws = [im.shape[:2] for im in pair_images]
            if cfg['blend_device'] == 'cpu':
                blender = FrameBlender(hws)
            else:
                from depth_anything_3.utils.video_gpu_blend import TensorFrameBlender
                blender = TensorFrameBlender(hws,device=cfg['blend_device'])
            qa,qb = corners(hws[0]),project_quad(rel,hws[1])
            count = max(2,round(cfg['zoom_seconds']*fps))
            for j in range(count):
                if j in [0,count-1]:
                    rgb = fit_frame(images[lens if j == 0 else lens+1],hw)
                else:
                    t = j/(count-1)
                    u = t*t*t*(10+t*(-15+6*t))
                    quad = interpolate_quad(qa,qb,u)
                    # Preserve native photo proportions even across differing aspects.
                    aspect = np.exp((1-u)*np.log(hws[0][1]/hws[0][0])+u*np.log(hws[1][1]/hws[1][0]))
                    active_h = min(h,max(1,round(w/aspect)))
                    active_w = min(w,max(1,round(active_h*aspect)))
                    rgb,_,_ = blender.render(pair_images,matrices,quad,(active_h,active_w),download_weights=False)
                    rgb = fit_frame(rgb,hw)
                write(rgb)
            report['segments'].append(dict(type='photo_zoom',lenses=[NAMES[lens],NAMES[lens+1]],start=start,frames=count))
        report.update(status='ok',output=str(path),fps=fps,frames=total,render_hw=list(hw),audio=False)
    except Exception as error:
        report.update(status='failed',error=str(error))
        raise
    finally:
        if writer is not None:
            writer.release()
        for reader in readers:
            reader.close()
        report['seconds'] = time.perf_counter()-started
        (out/'run_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'[Photo zoom inserts] saved {path}',flush=True)
    return report


if __name__ == '__main__':
    settings = json.loads('''{"fps":24,"zoom_seconds":4.0,"join_seconds":0.25,"blend_device":"cuda:0","image_subdir":null}''')
    work_dir = Path('/mnt/DataPart/PrivateSpace/jianghongda/data/00_1209_long_mid_short/')
    video_root = Path('/mnt/DataPart/PrivateSpace/jianghongda/data/00_1216_sharp_blending/')
    run_list = []
    skip_list = []
    failures = []
    for case in sorted(work_dir.iterdir()):
        if not case.is_dir() or case.name.startswith('.') or (run_list and case.name not in run_list) or case.name in skip_list:
            continue
        try:
            render_case(case,video_root/case.name,settings)
        except Exception as error:
            failures.append(case.name)
            print(f'[Photo zoom inserts] {case.name} failed: {error}',flush=True)
    if failures:
        raise SystemExit(f'Failed cases: {failures}')
