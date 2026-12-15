import importlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"DA3/src"))
cd = importlib.import_module("depth_anything_3.utils.close_depth")
pc = importlib.import_module("depth_anything_3.utils.depth_pointcloud")


class CloseDepthTest(unittest.TestCase):
    def test_guide_selects_same_side_long_anchor_and_ignores_absolute_scale(self):
        depth = np.array([[2.,10.],[2.,10.]])
        source = np.array([[.4,.4],[.6,.4],[.8,.4]])
        close_uv = source*4
        homography = np.diag([4.,4.,1.])
        guide = np.ones((5,5));guide[:,3:] = 10
        for scale in [.01,1.,1000.]:
            valid,z,stats = cd.sample_guided_long_depth(depth,source,close_uv,homography,guide*scale)
            np.testing.assert_array_equal(valid,[True,True,True])
            np.testing.assert_allclose(z,[2.,2.,10.])
            self.assertEqual(stats['guided_pixels'],3)
            # The middle query is geometrically nearer the back corner but its
            # close guide says foreground. Z must come from the front long anchor.
            self.assertNotEqual(z[1],depth[0,1])

    def test_smooth_long_geometry_is_interpolated_not_replaced_by_guide_values(self):
        depth = np.array([[2.,2.04],[2.,2.04]])
        source = np.array([[.4,.4],[.6,.4]])
        guide = np.full((5,5),10000.)
        valid,z,stats = cd.sample_guided_long_depth(depth,source,source*4,np.diag([4.,4.,1.]),guide)
        np.testing.assert_allclose(z,[2.016,2.024])
        self.assertEqual(stats['edge_selected_pixels'],0)
        self.assertTrue(valid.all())

    def test_invalid_guide_falls_back_without_filling_real_depth_holes(self):
        depth = np.array([[2.,10.],[2.,np.nan]])
        source = np.array([[.1,.1],[.9,.9],[-1.,0.]])
        valid,z,stats = cd.sample_guided_long_depth(depth,source,source*4,np.diag([4.,4.,1.]),np.zeros((5,5)))
        np.testing.assert_array_equal(valid,[True,False,False])
        np.testing.assert_allclose(z,[2.])
        self.assertEqual(stats['guided_pixels'],0)

    def test_preparation_saves_guide_and_removes_old_alignment_artifacts(self):
        raw = np.ones((1,8,10),np.float32)*17
        raw[:,:,5:] = 31
        prediction = SimpleNamespace(depth=raw)  # no intrinsics/extrinsics required
        with tempfile.TemporaryDirectory() as tmp:
            for name in ['close_depth_alignment.json','close_depth_aligned.npy','close_depth_compare.png']:
                (Path(tmp)/name).touch()
            guide,stats = cd.prepare_close_guidance(prediction,(40,50),tmp)
            self.assertEqual(stats['status'],'guidance_only')
            self.assertFalse(stats['scale_fitting'])
            self.assertGreater(stats['edge_pixels'],0)
            self.assertEqual(guide.shape,(40,50))
            self.assertTrue(np.isin(guide,[17.,31.]).all())
            for name in ['close_depth.npy','close_depth_native.npy','close_depth_edges.png',
                         'close_depth_guidance.json','close_depth_guidance.png']:
                self.assertTrue((Path(tmp)/name).is_file())
            self.assertFalse((Path(tmp)/'close_depth_alignment.json').exists())

    def test_discontinuity_fallback_preserves_depth_edges_and_real_holes(self):
        depth = np.array([[2.,4.,4.],[2.,4.,np.nan],[2.,4.,4.]])
        uv = np.array([[.25,.25],[.75,.25],[1.75,.75],[-.1,0],[2.,2.]])
        valid,z,filled = pc.sample_close_surface(depth,uv)
        np.testing.assert_array_equal(valid,[True,True,False,False,True])
        np.testing.assert_allclose(z,[2.,4.,4.])
        self.assertEqual(filled,3)

    def scene(self):
        h,w = 32,40
        k = np.array([[32.,0,20],[0,32.,16],[0,0,1.]])
        ks = np.stack([k,k.copy(),k.copy()]);ks[1,:2,:2] *= 2;ks[2,:2,:2] *= 4
        cameras = np.repeat(np.eye(4)[None,:3],3,axis=0)
        images = {n:np.full((h,w,3),c,np.uint8) for n,c in
                  [('long.jpg',[255,0,0]),('mid.jpg',[0,0,255]),('close.jpg',[0,255,0])]}
        return np.full((h,w),4.),k,cameras,ks,images

    def test_no_guide_keeps_close_texture_exclusive(self):
        result = pc.build_cloud(*self.scene(),return_stages=True,close_guidance=None)
        stats,stages = result[-2:]
        self.assertEqual(stats['lenses']['close']['geometry_source'],'long depth')
        self.assertEqual(stats['lenses']['close']['own_depth_pixels'],0)
        self.assertTrue(stats['lenses']['close']['exclusive_interior'])
        self.assertTrue(stages['_regions']['close'][2]['exclusive'])
        self.assertFalse(stages['_regions']['close'][1]['exclusive'])
        np.testing.assert_allclose(result[2][:,2],4.)

    def test_cloud_keeps_long_geometry_with_close_pixel_color_and_native_sampling(self):
        depth,k,cameras,ks,images = self.scene()
        with patch.object(pc,'MAX_CLOSE_POINTS',16):
            result = pc.build_cloud(depth,k,cameras,ks,images,return_stages=True,
                                    close_guidance=np.full((32,40),999.))
        xyz,rgb,stats,stages = result[2:]
        self.assertEqual(stats['close_sample_step'],1)
        self.assertEqual(stats['close_points'],32*40)
        self.assertEqual(stats['lenses']['close']['depth_guidance'],'close relative depth')
        self.assertEqual(stats['lenses']['close']['own_depth_pixels'],0)
        np.testing.assert_allclose(xyz[:,2],4.)
        labels = stages['_source_ids']['close']
        uv,z = pc.project(xyz,cameras[-1],ks[-1])
        interior = pc._feather(uv,(32,40)) >= 1-1e-6
        self.assertTrue((labels[interior] == 2).all())
        self.assertTrue((rgb[interior] == [0,255,0]).all())
