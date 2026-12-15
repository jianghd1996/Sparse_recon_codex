import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"DA3/src"))
a = importlib.import_module("depth_anything_3.utils.alpha_zoom")
pc = importlib.import_module("depth_anything_3.utils.depth_pointcloud")


class AlphaZoomTest(unittest.TestCase):
    def scene(self, hw=(64,80)):
        h,w = hw
        k = np.array([[float(w),0,w/2],[0,float(w),h/2],[0,0,1]])
        ks = np.stack([k,k.copy(),k.copy()]);ks[1,:2,:2] *= 2;ks[2,:2,:2] *= 4
        rotation = Rotation.from_euler('xyz',[1,2,3],degrees=True).as_matrix()
        center = np.array([.1,-.2,.3])
        e = np.column_stack([rotation,-rotation@center])
        cameras = np.repeat(e[None],3,axis=0)
        images = {name:np.full((h,w,3),color,np.uint8) for name,color in zip(a.LENS_NAMES,
                  [[255,0,0],[0,255,0],[0,0,255]])}
        return images,cameras,ks

    def test_native_close_view_preserves_checkerboard_pixels(self):
        images,cameras,ks = self.scene()
        y,x = np.indices(images['close.jpg'].shape[:2])
        images['close.jpg'] = np.repeat((((x+y)%2)*255).astype(np.uint8)[:,:,None],3,axis=2)
        originals = {name:image.copy() for name,image in images.items()}
        renderer = a.AlphaZoomRenderer(images,cameras,ks)
        rgb,weights,valid = renderer.render(cameras[-1],ks[-1],(64,80))
        np.testing.assert_array_equal(rgb[12:-12,12:-12],images['close.jpg'][12:-12,12:-12])
        np.testing.assert_allclose(weights[12:-12,12:-12,2],1.,atol=1e-6)
        self.assertTrue(valid.all())
        for name in images:
            np.testing.assert_array_equal(images[name],originals[name])

    def test_premultiplied_feather_has_no_dark_seam_and_weights_sum_to_one(self):
        images,cameras,ks = self.scene()
        images = {name:np.full_like(image,255) for name,image in images.items()}
        renderer = a.AlphaZoomRenderer(images,cameras,ks)
        rgb,weights,valid = renderer.render(cameras[0],ks[0],(64,80))
        np.testing.assert_array_equal(rgb[valid],255)
        np.testing.assert_allclose(weights.sum(2)[valid],1.,atol=1e-6)
        self.assertGreater(((weights[:,:,1] > .01)&(weights[:,:,1] < .99)).sum(),0)
        self.assertTrue(np.isfinite(weights).all())

    def test_outside_fov_is_black_and_translation_is_rejected(self):
        images,cameras,ks = self.scene()
        shifted = cameras.copy();shifted[-1,0,3] += 1
        with self.assertRaises(ValueError):
            a.AlphaZoomRenderer(images,shifted,ks)
        renderer = a.AlphaZoomRenderer(images,cameras,ks)
        with self.assertRaises(ValueError):
            renderer.render(shifted[-1],ks[-1],(64,80))
        target = ks[0].copy();target[0,2] += 10000
        rgb,weights,valid = renderer.render(cameras[0],target,(64,80))
        self.assertFalse(valid.any())
        self.assertFalse(rgb.any())
        self.assertFalse(weights.any())

    def test_video_writes_actual_frames_native_pngs_and_path_metadata(self):
        images,cameras,ks = self.scene((31,41))
        path_ks = pc.extend_zoom_endpoint(ks,(31,41))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'alpha.mp4'
            stats = a.save_alpha_zoom_video(images,cameras,ks,path_ks,(31,41),path,frame_count=5,fps=12)
            capture = cv2.VideoCapture(str(path))
            frames = []
            try:
                while True:
                    ok,frame = capture.read()
                    if not ok:
                        break
                    frames.append(frame)
            finally:
                capture.release()
            self.assertEqual(len(frames),5)
            self.assertEqual(frames[-1].shape[:2],(32,42))
            self.assertEqual(stats['frame_count'],5)
            self.assertFalse(stats['learned_fusion'])
            np.testing.assert_allclose(stats['intrinsics'][-1],path_ks[-1])
            for stem in ['start','middle','end']:
                with Image.open(Path(temp)/'alpha_preview'/f'{stem}.png') as im:
                    self.assertEqual(im.size,(41,31))
                self.assertTrue((Path(temp)/'alpha_preview'/f'{stem}_weights.png').is_file())
            self.assertEqual(json.loads(path.with_suffix('.json').read_text())['fps'],12)

    def test_batch_empty_run_list_selection_skip_and_recorded_input_directory(self):
        spec = importlib.util.spec_from_file_location("alpha_batch_entry",ROOT/'run_alpha_blending.py')
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for case,subdir in [('a','image_icc'),('b','image_three_lens')]:
                image_dir = root/case/subdir
                image_dir.mkdir(parents=True)
                for name in a.LENS_NAMES:
                    (image_dir/name).touch()
                stats_dir = root/case/'depth_pointcloud'
                stats_dir.mkdir()
                (stats_dir/'pointcloud_stats.json').write_text('{}')
            (root/'empty').mkdir()
            with patch.object(entry,'render_from_stats',return_value={}) as render:
                results = entry.run_batch(root,run_list=[])
                self.assertEqual([r['status'] for r in results],['ok','ok','skipped'])
                self.assertEqual(render.call_count,2)
                self.assertEqual(render.call_args_list[0].args[0],root/'a/image_icc')
                self.assertEqual(render.call_args_list[1].args[0],root/'b/image_three_lens')
                render.reset_mock()
                selected = entry.run_batch(root,run_list=['b'])
                self.assertEqual([r['case'] for r in selected],['b'])
                self.assertEqual(render.call_count,1)
                skipped = entry.run_batch(root,run_list=['a','b'],skip_list=['b'])
                self.assertEqual([r['case'] for r in skipped],['a'])
            # A recorded staging directory overrides a stale ICC output directory.
            for name in a.LENS_NAMES:
                (root/'b'/'image_icc').mkdir(exist_ok=True)
                (root/'b'/'image_icc'/name).touch()
            stats = dict(input_image_paths={name:'/old/server/image_three_lens/'+name for name in a.LENS_NAMES})
            self.assertEqual(entry.find_image_dir(root/'b',stats),root/'b/image_three_lens')
            self.assertEqual(entry.find_image_dir(root/'b',stats,'image_icc'),root/'b/image_icc')

    def test_standalone_entrypoint_uses_cached_cameras_without_gpu_or_da3(self):
        images,cameras,ks = self.scene((32,40))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name,image in images.items():
                Image.fromarray(image).save(root/name)
            stats = dict(input_names=list(images),extrinsics=cameras.tolist(),intrinsics_native=ks.tolist(),
                         input_hw={name:list(image.shape[:2]) for name,image in images.items()},
                         video_end_zoom=1.25,video_frames=3,video_fps=12)
            (root/'stats.json').write_text(json.dumps(stats))
            result = subprocess.run([sys.executable,str(ROOT/'run_alpha_blending.py'),
                '--image-dir',str(root),'--camera-stats',str(root/'stats.json')],
                capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertTrue((root/'long_to_close_alpha.mp4').is_file())
            result_stats = json.loads((root/'long_to_close_alpha.json').read_text())
            self.assertEqual(result_stats['frame_count'],3)
            self.assertEqual(result_stats['render_hw'],[32,40])
