import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace,ModuleType
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'DA3/src'))
from pipeline_service_alpha_recon import SparseRecon
from depth_anything_3.utils.alpha_recon_export import export_depth_reconstruction
from depth_anything_3.utils.alpha_zoom import LENS_NAMES
from depth_anything_3.utils.long_geometry import resize_intrinsics


class AlphaReconstructionTest(unittest.TestCase):
    def scene(self, root, cached=True):
        case = root/'case'
        image_dir = case/'image'
        image_dir.mkdir(parents=True)
        h,w = 32,40
        colors = [[255,0,0],[0,255,0],[0,0,255]]
        for name,color in zip(LENS_NAMES,colors):
            Image.fromarray(np.full((h,w,3),color,np.uint8)).save(image_dir/name)
        k = np.array([[40.,0,20],[0,40.,16],[0,0,1.]])
        ks = np.stack([k,k.copy(),k.copy()]);ks[1,:2,:2] *= 2;ks[2,:2,:2] *= 4
        es = np.repeat(np.eye(4)[None,:3],3,axis=0)
        if cached:
            directory = case/'depth_pointcloud'
            directory.mkdir()
            (directory/'pointcloud_stats.json').write_text(json.dumps(dict(
                input_names=list(LENS_NAMES),extrinsics=es.tolist(),intrinsics_native=ks.tolist(),
                input_hw={name:[h,w] for name in LENS_NAMES})))
        return case,k,ks,es

    def prediction(self, paths):
        n = len(paths)
        depth = np.full((n,8,10),4.,np.float32)
        k = np.array([[10.,0,5],[0,10.,4],[0,0,1.]])
        es = np.repeat(np.eye(4)[None,:3],n,axis=0)
        es[:,0,3] = np.arange(n)*.01  # independent estimated poses, not alpha path
        processed = []
        for path in paths:
            with Image.open(path) as image:
                processed.append(np.asarray(image.convert('RGB').resize((10,8))))
        return SimpleNamespace(depth=depth,intrinsics=np.repeat(k[None],n,axis=0),extrinsics=es,
                               conf=np.ones_like(depth),processed_images=np.stack(processed),scale_factor=100.)

    def test_pipeline_alpha_then_da3_then_dense_uses_all_lossless_frames_and_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            case,_,_,_ = self.scene(Path(temp))
            original = (case/'image/close.jpg').read_bytes()
            pipeline = SparseRecon(dict(sample_count=4,video_length=7,max_init_points=100,device='cpu'))
            events = []
            def predict(paths,res):
                events.append('da3')
                self.assertTrue((case/'alpha_reconstruction/alpha.mp4').is_file())
                self.assertEqual(len(paths),7)
                self.assertEqual(res,540)
                self.assertEqual(len({p.name for p in paths}),7)
                self.assertTrue(all(p.suffix == '.png' for p in paths))
                self.assertEqual([p.name for p in paths[-3:]],['input_long.png','input_mid.png','input_close.png'])
                return self.prediction(paths)
            def reconstruct(work_dir,export_dir,mode,count):
                events.append('dense')
                self.assertEqual(count,7)
                self.assertEqual(mode,'scene')
                self.assertTrue((work_dir/'sparse/0/images.bin').is_file())
                self.assertTrue((work_dir/'sparse/0/points3D.ply').is_file())
            with patch.object(pipeline,'_predict',side_effect=predict),patch.object(pipeline,'_reconstruct',side_effect=reconstruct):
                result = pipeline(case)
            self.assertEqual(events,['da3','dense'])
            output = case/'alpha_reconstruction'
            report = json.loads((output/'run_report.json').read_text())
            self.assertEqual(report['status'],'ok')
            self.assertEqual(report['training']['sample_indices'],[0,2,4,6])
            self.assertEqual(report['training']['sampled_count'],4)
            self.assertEqual(report['training']['input_count'],3)
            self.assertEqual(report['da3_export']['image_count'],7)
            self.assertLessEqual(report['da3_export']['init_points'],100)
            self.assertTrue((case/'depth_pointcloud/pointcloud_stats.json').is_file())
            self.assertEqual((case/'image/close.jpg').read_bytes(),original)
            self.assertEqual(Path(result),case/'export_alpha_reconstruction')

    def test_fresh_case_bootstraps_only_source_camera_then_reestimates_video(self):
        with tempfile.TemporaryDirectory() as temp:
            case,k,ks,es = self.scene(Path(temp),cached=False)
            pipeline = SparseRecon(dict(sample_count=3,video_length=5,run_3dgs_iter=False,max_init_points=100))
            calls = []
            def predict(paths,res):
                calls.append((list(paths),res))
                return self.prediction(paths)
            with patch.object(pipeline,'_predict',side_effect=predict),patch(
                    'pipeline_service_alpha_recon.calibrate_lenses',return_value=(es,ks,{})):
                pipeline(case)
            self.assertEqual(len(calls),2)
            self.assertEqual(calls[0][0][0].name,'long.jpg')
            self.assertEqual(calls[0][1],840)
            self.assertEqual(len(calls[1][0]),6)
            self.assertEqual(calls[1][1],540)
            self.assertTrue((case/'alpha_reconstruction/source_cameras.json').is_file())

    def test_da3_failure_does_not_run_reconstruction_and_report_is_failed(self):
        with tempfile.TemporaryDirectory() as temp:
            case,_,_,_ = self.scene(Path(temp))
            pipeline = SparseRecon(dict(sample_count=2,video_length=3))
            with patch.object(pipeline,'_predict',side_effect=RuntimeError('simulated OOM')),patch.object(pipeline,'_reconstruct') as dense:
                with self.assertRaisesRegex(RuntimeError,'simulated OOM'):
                    pipeline(case)
                dense.assert_not_called()
            report = json.loads((case/'alpha_reconstruction/run_report.json').read_text())
            self.assertEqual(report['status'],'failed')
            self.assertEqual(report['stage'],'da3_multiframe')

    @unittest.skipUnless(importlib.util.find_spec('pycolmap'),'pycolmap not available')
    def test_export_reads_back_in_pycolmap_without_rig_api_and_preserves_camera_units(self):
        import pycolmap
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = []
            for i in range(2):
                path = root/f'{i:03d}.png'
                Image.new('RGB',(40,32),(100,150,200)).save(path)
                paths.append(path)
            pred = self.prediction(paths)
            pred.extrinsics[:,:,3] = [0,0,-2]
            stats = export_depth_reconstruction(pred,paths,root/'model',max_init_points=100)
            recon = pycolmap.Reconstruction(str(root/'model/sparse/0'))
            self.assertEqual(len(recon.cameras),2)
            self.assertEqual(len(recon.images),2)
            self.assertEqual(len(recon.points3D),stats['init_points'])
            self.assertEqual(sorted(im.name for im in recon.images.values()),['000.png','001.png'])
            np.testing.assert_allclose(recon.cameras[1].params,[40,40,20,16])
            xyz = np.stack([p.xyz for p in recon.points3D.values()])
            np.testing.assert_allclose(xyz[:,2],6.)  # depth 4 and translation -2; ignore scale_factor=100

    def test_dense_wrapper_passes_existing_extension_contract_without_resampling(self):
        module = ModuleType('Reconstruction_full')
        calls = {}
        class Reconstruction:
            def __init__(self,**kwargs):
                calls['init'] = kwargs
            def __call__(self,**kwargs):
                calls['run'] = kwargs
                return 'done'
        module.Reconstruction = Reconstruction
        pipeline = SparseRecon(dict(device='cpu'))
        with patch.dict(sys.modules,{'Reconstruction_full':module}):
            self.assertEqual(pipeline._reconstruct('work','export','scene',43),'done')
        self.assertEqual(calls['init'],dict(preload=True,dense_init_scene=False))
        self.assertEqual(calls['run']['max_frames'],43)
        self.assertTrue(calls['run']['use_exists_only'])
        self.assertEqual(calls['run']['work_dir'],Path('work'))
        self.assertEqual(calls['run']['circle'],0)

    def test_da3_wrapper_estimates_cameras_without_injecting_alpha_path(self):
        module = ModuleType('DA3.run_da3_full_crop_dev')
        calls = {}
        model = SimpleNamespace(to=lambda *args,**kwargs: calls.setdefault('moves',[]).append((args,kwargs)))
        prediction = SimpleNamespace(depth=np.ones((1,2,2)))
        def infer(images,**kwargs):
            calls['images'],calls['kwargs'] = images,kwargs
            return prediction,None
        model.inference = infer
        module.run_DA3 = lambda *args,**kwargs: SimpleNamespace(model=model)
        pipeline = SparseRecon(dict(device='cpu'))
        with patch.dict(sys.modules,{'DA3.run_da3_full_crop_dev':module}):
            self.assertIs(pipeline._predict([Path('alpha_000000.png')],540),prediction)
        self.assertFalse(calls['kwargs']['infer_gs'])
        self.assertEqual(calls['kwargs']['process_res'],540)
        self.assertNotIn('extrinsics',calls['kwargs'])
        self.assertNotIn('intrinsics',calls['kwargs'])
        self.assertEqual(calls['moves'][-1][0],('cpu',))

    def test_sampling_configuration_rejects_too_many_frames(self):
        with self.assertRaises(ValueError):
            SparseRecon(dict(sample_count=8,video_length=7))
