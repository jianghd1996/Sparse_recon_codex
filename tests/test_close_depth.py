import importlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"DA3/src"))
cd = importlib.import_module("depth_anything_3.utils.close_depth")
pc = importlib.import_module("depth_anything_3.utils.depth_pointcloud")


class CloseDepthTest(unittest.TestCase):
    def test_scale_robust_to_bad_pixels_and_rejects_inconsistent_shape(self):
        x = np.linspace(1,5,1000)
        y = x*3
        y[:80] *= 10
        scale,stats = cd.fit_depth_scale(x,y)
        self.assertAlmostEqual(scale,3.)
        self.assertEqual(stats['status'],'aligned')
        self.assertLess(stats['inliers'],1000)
        scale,stats = cd.fit_depth_scale(np.ones(1000),np.linspace(1,10,1000))
        self.assertIsNone(scale)
        self.assertEqual(stats['status'],'fallback')
        self.assertIsNone(cd.fit_depth_scale(np.zeros(200),np.ones(200))[0])

    def test_alignment_accounts_for_rotation_camera_z_and_saves_diagnostics(self):
        h,w = 40,56
        kl = np.array([[40.,0,28],[0,40.,20],[0,0,1]])
        kc = kl.copy();kc[:2,:2] *= 2
        r = Rotation.from_euler('y',12,degrees=True).as_matrix()
        e = np.eye(4)[:3];e[:,3] = [0,0,-3]
        cameras = np.stack([e,e,r@e])
        yy,xx = np.mgrid[:h,:w]
        rays = np.c_[xx.ravel(),yy.ravel(),np.ones(h*w)]@np.linalg.inv(kc).T
        # Long camera sees plane Z=4; close has rotated axes at the same center.
        target = (4/(rays@r)[:,2]).reshape(h,w)
        prediction = SimpleNamespace(depth=(target/2.5)[None],intrinsics=kc[None])
        with tempfile.TemporaryDirectory() as tmp:
            aligned,stats = cd.prepare_close_depth(prediction,(h,w),np.full((h,w),4.),kl,cameras,kc,tmp)
            self.assertEqual(stats['status'],'aligned')
            self.assertAlmostEqual(stats['scale'],2.5,places=5)
            np.testing.assert_allclose(aligned,target,rtol=1e-5)
            reference = np.load(Path(tmp)/'close_depth_long_reference.npy')
            np.testing.assert_allclose(reference,target,rtol=1e-5)
            self.assertTrue((Path(tmp)/'close_depth_alignment.json').exists())

    def test_discontinuity_fallback_preserves_depth_edges_and_real_holes(self):
        depth = np.array([[2.,4.,4.],[2.,4.,np.nan],[2.,4.,4.]])
        uv = np.array([[.25,.25],[.75,.25],[1.75,.75],[-.1,0],[2.,2.]])
        valid,z,filled = pc.sample_close_surface(depth,uv)
        np.testing.assert_array_equal(valid,[True,True,False,False,True])
        np.testing.assert_allclose(z,[2.,4.,4.])
        self.assertEqual(filled,3)

    def test_depth_fallback_keeps_close_texture_exclusive(self):
        h,w = 32,40
        k = np.array([[32.,0,20],[0,32.,16],[0,0,1.]])
        ks = np.stack([k,k.copy(),k.copy()]);ks[1,:2,:2] *= 2;ks[2,:2,:2] *= 4
        cameras = np.repeat(np.eye(4)[None,:3],3,axis=0)
        images = {n:np.full((h,w,3),c,np.uint8) for n,c in
                  [('long.jpg',[255,0,0]),('mid.jpg',[0,0,255]),('close.jpg',[0,255,0])]}
        result = pc.build_cloud(np.full((h,w),4.),k,cameras,ks,images,
                                return_stages=True,close_depth=None)
        stats,stages = result[-2:]
        self.assertEqual(stats['lenses']['close']['geometry_source'],'long depth')
        self.assertEqual(stats['lenses']['close']['own_depth_pixels'],0)
        self.assertTrue(stats['lenses']['close']['exclusive_interior'])
        self.assertTrue(stages['_regions']['close'][2]['exclusive'])
        self.assertFalse(stages['_regions']['close'][1]['exclusive'])
        # Fallback preserves geometry instead of accepting unreliable close depth.
        np.testing.assert_allclose(result[2][:,2],4.)

    def test_refinement_adds_native_close_pixels_and_replaces_old_surface(self):
        h,w = 32,40
        k = np.array([[32.,0,20],[0,32.,16],[0,0,1.]])
        ks = np.stack([k,k.copy(),k.copy()]);ks[1,:2,:2] *= 2;ks[2,:2,:2] *= 4
        cameras = np.repeat(np.eye(4)[None,:3],3,axis=0)
        images = {n:np.full((h,w,3),c,np.uint8) for n,c in
                  [('long.jpg',[255,0,0]),('mid.jpg',[0,0,255]),('close.jpg',[0,255,0])]}
        own = np.full((h,w),4.2)
        own[16,20] = np.nan  # an invalid close pixel falls back to long
        with patch.object(pc,'MAX_CLOSE_POINTS',16):
            base,base_rgb,xyz,rgb,stats,stages = pc.build_cloud(
                np.full((h,w),4.),k,cameras,ks,images,True,own)
        self.assertTrue(stages['_regions']['close'][2]['exclusive'])
        self.assertTrue(stats['lenses']['close']['exclusive_interior'])
        self.assertEqual(stats['close_sample_step'],1)
        self.assertEqual(stats['close_points'],h*w)
        self.assertGreater(stats['removed_close_coarse_points'],0)
        labels = stages['_source_ids']['close']
        uv,z = pc.project(xyz,cameras[-1],ks[-1])
        interior = pc._feather(uv,(h,w)) >= 1-1e-6
        self.assertTrue((labels[interior] == 2).all())
        fine = labels == 2
        self.assertTrue(np.isclose(z[fine],4.2).any())
        center = fine&np.isclose(uv[:,0],20)&np.isclose(uv[:,1],16)
        np.testing.assert_allclose(z[center],4.)
        np.testing.assert_array_equal(rgb[fine&interior],[ [0,255,0] ]*int((fine&interior).sum()))
        self.assertEqual(stats['lenses']['close']['geometry_source'],'close DA3 aligned to long')
        # Edge returns to long geometry, avoiding a depth step at the replacement boundary.
        edge = fine&(uv[:,0] < .1)
        np.testing.assert_allclose(z[edge],4.,atol=1e-6)
        np.testing.assert_allclose(base[:,2],4.)
