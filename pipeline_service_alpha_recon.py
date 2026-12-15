"""Three photos -> alpha zoom -> fresh multi-frame DA3 -> existing 3DGS optimizer."""
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'DA3/src'))
from run_alpha_blending import find_image_dir
from depth_anything_3.utils.alpha_zoom import LENS_NAMES,save_alpha_zoom_video
from depth_anything_3.utils.alpha_recon_export import export_depth_reconstruction
from depth_anything_3.utils.depth_pointcloud import fit_video_hw,extend_zoom_endpoint,calibrate_lenses
from depth_anything_3.utils.long_geometry import load_rgb,resize_intrinsics


class SparseRecon:
    def __init__(self, json_args=None):
        supplied = json.loads(json_args) if isinstance(json_args,str) else (json_args or {})
        self.args = dict(sample_count=40,video_length=161,video_fps=24,end_zoom=1.25,
                         include_input_images=True,da3_process_res=540,max_init_points=300000,
                         confidence_percentile=20,run_3dgs_iter=True,image_subdir=None,device='cuda:0')
        self.args.update(supplied)
        if self.args['sample_count'] < 2 or self.args['video_length'] < self.args['sample_count']:
            raise ValueError('Require 2 <= sample_count <= video_length')
        self._da3 = None
        self._device_ready = False
        self._cuda_visible_devices = None

    def prepare_device(self):
        """Initialize once before alpha rendering; CUDA failures abort the batch early.

        Device indices are logical indices AFTER CUDA_VISIBLE_DEVICES filtering.
        Only the entrypoint sets its default visibility, before importing torch.
        """
        if self._device_ready:
            if self.args['device'] != 'cpu' and os.environ.get('CUDA_VISIBLE_DEVICES') != self._cuda_visible_devices:
                raise RuntimeError('CUDA_VISIBLE_DEVICES changed after initialization; restart Python with a fixed device mask')
            return
        if self.args['device'] == 'cpu':
            self._device_ready = True
            return
        import torch
        device = torch.device(self.args['device'])
        if device.type != 'cuda':
            raise ValueError('This experiment supports cpu or cuda devices')
        index = 0 if device.index is None else device.index
        visible = os.environ.get('CUDA_VISIBLE_DEVICES','<unset>')
        count = torch.cuda.device_count()
        print(f'[Alpha recon CUDA] CUDA_VISIBLE_DEVICES={visible}; requested=cuda:{index}; '
              f'torch_device_count={count}',flush=True)
        try:
            if count < 1 or index < 0 or index >= count:
                raise RuntimeError(f'logical cuda:{index} is outside available indices 0..{count-1}')
            torch.cuda.set_device(index)
            torch.cuda.init()
            # Exercise real allocation, not only the NVML-based device count.
            probe = torch.empty(1,device=f'cuda:{index}')
            torch.cuda.synchronize(index)
            del probe
            name = torch.cuda.get_device_name(index)
        except Exception as error:
            raise RuntimeError(
                f'CUDA initialization failed before alpha rendering: mask={visible}, logical=cuda:{index}, '
                f'reported_count={count}. Start a NEW Python process with exactly one healthy GPU, e.g. '
                f'CUDA_VISIBLE_DEVICES=2 python run_test_alpha_recon.py, and keep device="cuda:0". '
                f'If it still fails, check that GPU with nvidia-smi. Original error: {error}') from error
        self.args['device'] = f'cuda:{index}'
        self._cuda_visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES')
        self._device_ready = True
        print(f'[Alpha recon CUDA] ready: {self.args["device"]} ({name})',flush=True)

    def _predict(self, paths, process_res):
        self.prepare_device()
        import torch
        if self._da3 is None:
            from DA3.run_da3_full_crop_dev import run_DA3
            model_path = ROOT/'Cloud_Models/Saliency-Face-DA3/besthumanmodel_lr1e_6_ckpt2.pt'
            self._da3 = run_DA3(str(model_path),device=torch.device(self.args['device']))
        self._da3.model.to(device=self.args['device'])
        try:
            prediction = self._da3.model.inference(
                [str(path) for path in paths],infer_gs=False,export_dir=None,export_format='mini_npz',
                use_ray_pose=True,process_res=process_res,process_res_method='upper_bound_resize')
            return prediction[0] if isinstance(prediction,tuple) else prediction
        finally:
            self._da3.model.to('cpu')
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _sources(self, case, output):
        cached = case/'depth_pointcloud/pointcloud_stats.json'
        if not cached.is_file():
            cached = output/'source_cameras.json'
        if cached.is_file():
            with open(cached,encoding='utf-8') as file:
                stats = json.load(file)
            image_dir = find_image_dir(case,stats,self.args['image_subdir'])
            images = {name:load_rgb(image_dir/name) for name in LENS_NAMES}
            order = [stats['input_names'].index(name) for name in LENS_NAMES]
            cameras = np.asarray(stats['extrinsics'],dtype=np.float64)[order]
            ks = np.asarray(stats['intrinsics_native'],dtype=np.float64)[order]
            for i,(name,image) in enumerate(images.items()):
                old_hw = stats['input_hw'][name]
                if abs(old_hw[1]/old_hw[0]-image.shape[1]/image.shape[0]) > .005:
                    raise ValueError(f'{name} no longer matches cached camera calibration')
                ks[i] = resize_intrinsics(ks[i],old_hw,image.shape[:2])
            return images,cameras,ks,str(cached)
        # Fresh cases need source calibration before alpha warping. This single
        # long-view bootstrap supplies only source K/pose; it is not reconstruction.
        image_dir = find_image_dir(case,{},self.args['image_subdir'])
        images = {name:load_rgb(image_dir/name) for name in LENS_NAMES}
        print('[Alpha recon] no cached cameras; bootstrapping long source calibration',flush=True)
        prediction = self._predict([image_dir/'long.jpg'],840)
        k = resize_intrinsics(prediction.intrinsics[0],prediction.depth.shape[-2:],images['long.jpg'].shape[:2])
        e = np.asarray(prediction.extrinsics[0],dtype=np.float64)[:3,:4]
        cameras,ks,diagnostics = calibrate_lenses(images,e,k)
        with open(output/'source_cameras.json','w',encoding='utf-8') as file:
            json.dump(dict(input_names=list(images),extrinsics=cameras.tolist(),intrinsics_native=ks.tolist(),
                           input_hw={name:list(image.shape[:2]) for name,image in images.items()},
                           input_image_paths={name:str((image_dir/name).resolve()) for name in images},
                           alignment=diagnostics),file,indent=2)
        return images,cameras,ks,'single long bootstrap + lens matching'

    def _reconstruct(self, work_dir, export_dir, mode, image_count):
        # Use the deployed reconstruction extension and its existing call contract.
        # Do not keep its GPU allocations resident across the next case's DA3 pass.
        from Reconstruction_full import Reconstruction
        reconstructor = Reconstruction(preload=True,dense_init_scene=False)
        try:
            return reconstructor(work_dir=Path(work_dir),export_dir=Path(export_dir),mode=mode,
                                 circle=0,max_frames=image_count,use_exists_only=True)
        finally:
            del reconstructor
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def __call__(self, work_dir, export_dir=None, mode='scene'):
        case = Path(work_dir)
        output = case/'alpha_reconstruction'
        output.mkdir(parents=True,exist_ok=True)
        image_dir = output/'image'
        image_dir.mkdir(exist_ok=True)
        export_dir = Path(export_dir) if export_dir else case/'export_alpha_reconstruction'
        report = dict(status='running',stage='cuda_initialization',timings={},settings=self.args,
                      limitation='same-center zoom has no new translational parallax')
        started = time.perf_counter()
        def save_report():
            with open(output/'run_report.json','w',encoding='utf-8') as file:
                json.dump(report,file,indent=2)
        save_report()
        try:
            self.prepare_device()
            report['stage'] = 'source_calibration'
            stage_started = time.perf_counter()
            images,cameras,ks,source = self._sources(case,output)
            report['source_calibration'] = source
            report['timings']['source_calibration'] = time.perf_counter()-stage_started
            # Retire only this experiment's generated training images. Original
            # photos and prior point-cloud results remain outside this directory.
            for pattern in ['alpha_*.png','input_*.png']:
                for path in image_dir.glob(pattern):
                    path.unlink()
            hw = fit_video_hw([image.shape[:2] for image in images.values()])
            path_ks = np.stack([resize_intrinsics(k,image.shape[:2],hw) for k,image in zip(ks,images.values())])
            path_ks = extend_zoom_endpoint(path_ks,hw,self.args['end_zoom'])
            report['stage'] = 'alpha_video'
            stage_started = time.perf_counter()
            alpha = save_alpha_zoom_video(images,cameras,ks,path_ks,hw,output/'alpha.mp4',
                frame_count=self.args['video_length'],fps=self.args['video_fps'],
                sample_dir=image_dir,sample_count=self.args['sample_count'])
            paths = [image_dir/name for name in alpha['sampled_images']]
            if self.args['include_input_images']:
                for name,image in images.items():
                    path = image_dir/f'input_{Path(name).stem}.png'
                    Image.fromarray(image).resize((hw[1],hw[0]),Image.Resampling.LANCZOS).save(path)
                    paths.append(path)
            manifest = dict(image_names=[path.name for path in paths],sample_indices=alpha['sample_indices'],
                            sampled_count=len(alpha['sample_indices']),input_count=len(paths)-len(alpha['sample_indices']),
                            total_count=len(paths),training_hw=list(hw),lossless_sampling=True)
            with open(output/'training_manifest.json','w',encoding='utf-8') as file:
                json.dump(manifest,file,indent=2)
            report['training'] = manifest
            report['timings']['alpha_video_and_sampling'] = time.perf_counter()-stage_started
            report['stage'] = 'da3_multiframe'
            save_report()
            stage_started = time.perf_counter()
            # Deliberately do NOT supply alpha's known source/path poses or K:
            # this experiment evaluates a new DA3 estimate on video + original GT.
            prediction = self._predict(paths,self.args['da3_process_res'])
            report['timings']['da3_multiframe'] = time.perf_counter()-stage_started
            report['stage'] = 'colmap_export'
            stage_started = time.perf_counter()
            report['da3_export'] = export_depth_reconstruction(prediction,paths,output,
                self.args['max_init_points'],self.args['confidence_percentile'])
            del prediction
            report['timings']['colmap_export'] = time.perf_counter()-stage_started
            if self.args['run_3dgs_iter']:
                report['stage'] = '3dgs_reconstruction'
                save_report()
                stage_started = time.perf_counter()
                export_dir.mkdir(parents=True,exist_ok=True)
                self._reconstruct(output,export_dir,mode,len(paths))
                report['timings']['3dgs_reconstruction'] = time.perf_counter()-stage_started
            report.update(status='ok',stage='finished',export_dir=str(export_dir))
        except Exception as error:
            report.update(status='failed',error=str(error))
            raise
        finally:
            report['timings']['total'] = time.perf_counter()-started
            save_report()
            print(f"[Alpha recon timing] {case.name}: {report['timings']}; status={report['status']}",flush=True)
        return str(export_dir)
