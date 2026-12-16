import importlib
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'DA3/src'))
v = importlib.import_module('depth_anything_3.utils.video_spiral_blend')
g = importlib.import_module('depth_anything_3.utils.video_gpu_blend')


class TensorVideoBlendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def scene(self):
        hw = (64,80)
        rng = np.random.default_rng(43)
        image = cv2.GaussianBlur(rng.integers(0,256,(*hw,3),np.uint8),(5,5),1.)
        hs = [np.eye(3),np.array([[.5,0,20],[0,.5,16],[0,0,1.]]),
              np.array([[.25,0,30],[0,.25,24],[0,0,1.]])]
        return hw,[image.copy() for _ in hs],hs

    def test_tensor_blend_matches_opencv_baseline(self):
        hw,images,hs = self.scene()
        quad = v.zoom_quad([v.project_quad(h,hw) for h in hs],.37)
        expected,ew,ec = v.FrameBlender([hw]*3).render(images,hs,quad,hw)
        actual,aw,ac = g.TensorFrameBlender([hw]*3,device='cpu').render(images,hs,quad,hw)
        self.assertLess(abs(expected.astype(float)-actual).mean(),1.)
        np.testing.assert_allclose(aw,ew,atol=.02)
        self.assertAlmostEqual(ac,ec,places=5)

    def test_trimmed_border_matches_cpu_and_keeps_long_base(self):
        hw,images,hs = self.scene()
        expected,ew,_ = v.FrameBlender([hw]*3,border_trim=.12).render(images,hs,v.corners(hw),hw)
        actual,aw,_ = g.TensorFrameBlender([hw]*3,device='cpu',border_trim=.12).render(images,hs,v.corners(hw),hw)
        self.assertLess(abs(expected.astype(float)-actual).mean(),1.)
        np.testing.assert_allclose(aw,ew,atol=.02)
        self.assertEqual(aw[0,0,0],1.)

    def test_dynamic_trim_updates_tensor_mask_without_recreating_blender(self):
        hw,images,hs = self.scene()
        blender = g.TensorFrameBlender([hw]*3,device='cpu')
        initial = blender.masks[-1].clone()
        for trim in [.02,.06,.08,0.]:
            blender.set_border_trim(trim)
            expected,ew,_ = v.FrameBlender([hw]*3,border_trim=trim).render(images,hs,v.corners(hw),hw)
            actual,aw,_ = blender.render(images,hs,v.corners(hw),hw)
            self.assertLess(abs(expected.astype(float)-actual).mean(),1.)
            np.testing.assert_allclose(aw,ew,atol=.02)
            self.assertEqual(aw[0,0,0],1.)
        torch.testing.assert_close(blender.masks[-1],initial)

    def test_zoom_layer_opacity_premultiplies_color_and_alpha(self):
        hw,_,hs = self.scene()
        images = [np.full((*hw,3),color,np.uint8) for color in [[255,0,0],[0,255,0],[0,0,255]]]
        quad = v.project_quad(hs[-1],hw)
        for opacities in [[1.,0.,0.],[1.,1.,0.],[1.,.5,.5],[1.,1.,1.]]:
            rgb,w,_ = v.FrameBlender([hw]*3).render(images,hs,quad,hw,layer_opacities=opacities)
            actual,aw,c = g.TensorFrameBlender([hw]*3,device='cpu').render(images,hs,quad,hw,layer_opacities=opacities)
            np.testing.assert_allclose(aw,w,atol=.02)
            self.assertLess(abs(rgb.astype(float)-actual).mean(),1.)
            self.assertEqual(c,1.)
            mid,close = opacities[1:]
            np.testing.assert_allclose(aw[hw[0]//2,hw[1]//2],[(1-mid)*(1-close),mid*(1-close),close],atol=1e-5)

    def test_tensor_identity_close_keeps_native_checkerboard(self):
        hw,images,hs = self.scene()
        y,x = np.indices(hw)
        images[-1] = np.repeat((((x+y)%2)*255).astype(np.uint8)[:,:,None],3,axis=2)
        quad = v.project_quad(hs[-1],hw)
        rgb,weights,coverage = g.TensorFrameBlender([hw]*3,device='cpu').render(images,hs,quad,hw)
        np.testing.assert_array_equal(rgb[12:-12,12:-12],images[-1][12:-12,12:-12])
        self.assertEqual(coverage,1.)
        np.testing.assert_allclose(weights.sum(2),1.,atol=1e-6)

    def test_tensor_local_residual_and_confidence_match_cpu_path(self):
        hw,images,hs = self.scene()
        correction = dict(flow=np.full((*hw,2),.7,np.float32),
                          confidence=np.full(hw,.3,np.float32),scale=np.eye(3))
        residuals = [None,correction,correction]
        quad = v.zoom_quad([v.project_quad(h,hw) for h in hs],.7)
        expected,ew,_ = v.FrameBlender([hw]*3).render(images,hs,quad,hw,residuals)
        actual,aw,_ = g.TensorFrameBlender([hw]*3,device='cpu').render(images,hs,quad,hw,residuals)
        self.assertLess(abs(expected.astype(float)-actual).mean(),1.5)
        np.testing.assert_allclose(aw,ew,atol=.025)

    def test_tensor_low_confidence_does_not_reveal_wider_lenses_in_close_core(self):
        hw,_,hs = self.scene()
        images = [np.full((*hw,3),color,np.uint8) for color in
                  [[255,0,0],[0,255,0],[0,0,255]]]
        blender = g.TensorFrameBlender([hw]*3,device='cpu')
        quad = v.project_quad(hs[-1],hw)
        for confidence in [0.,.1,.5,1.]:
            correction = dict(flow=np.zeros((*hw,2),np.float32),
                confidence=np.full(hw,confidence,np.float32),scale=np.eye(3))
            rgb,weights,_ = blender.render(images,hs,quad,hw,[None,correction,correction])
            np.testing.assert_array_equal(rgb[20:-20,20:-20],np.full((24,40,3),[0,0,255],np.uint8))
            np.testing.assert_allclose(weights[20:-20,20:-20,2],1.,atol=1e-6)

    def test_weight_readback_can_be_skipped(self):
        hw,images,hs = self.scene()
        rgb,weights,coverage = g.TensorFrameBlender([hw]*3,device='cpu').render(images,hs,v.corners(hw),hw,download_weights=False)
        self.assertIsNone(weights)
        self.assertEqual(rgb.shape,(*hw,3))
        self.assertEqual(coverage,1.)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_actual_cuda_matches_tensor_reference(self):
        hw,images,hs = self.scene()
        quad = v.zoom_quad([v.project_quad(h,hw) for h in hs],.4)
        expected,_,_ = g.TensorFrameBlender([hw]*3,device='cpu').render(images,hs,quad,hw)
        actual,_,_ = g.TensorFrameBlender([hw]*3,device='cuda:0').render(images,hs,quad,hw)
        np.testing.assert_allclose(actual,expected,atol=2)
