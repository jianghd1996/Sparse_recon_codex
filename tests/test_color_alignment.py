import importlib
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"DA3/src"))
ca = importlib.import_module("depth_anything_3.utils.color_alignment")
pc = importlib.import_module("depth_anything_3.utils.depth_pointcloud")


class ColorAlignmentTest(unittest.TestCase):
    def test_robust_linear_fit_with_outliers(self):
        rng = np.random.default_rng(43)
        x = rng.uniform(.05, .65, (10000,3))
        gain, bias = np.array([.8,1.1,.9]), np.array([.02,-.01,.03])
        y = x*gain+bias
        y[:1000] = rng.uniform(.05,.8,(1000,3))
        g,b,stats = ca.fit_color(x,y)
        self.assertEqual(stats['status'], 'applied')
        np.testing.assert_allclose(g,gain,atol=.005)
        np.testing.assert_allclose(b,bias,atol=.003)
        self.assertLess(stats['error_after'], stats['error_before']*.05)

    def test_skips_uninformative_data(self):
        for x in [np.ones((1000,3)),np.full((1000,3),.3),np.empty((0,3))]:
            g,b,stats = ca.fit_color(x,x)
            self.assertIsNone(g)
            self.assertEqual(stats['status'],'skipped')

    def test_calibrated_zoom_corrects_native_photo_without_mutation(self):
        h,w = 240,320
        y,x = np.mgrid[:h,:w]
        linear = np.stack([.12+.35*x/w,.15+.35*y/h,.1+.2*x/w+.2*y/h],axis=-1)
        long = ca.to_srgb(linear)
        kl = np.array([[180.,0,160],[0,180.,120],[0,0,1]])
        kc = kl.copy();kc[:2,:2] *= 2
        mapped = cv2.warpPerspective(long,kc@np.linalg.inv(kl),(w,h))
        close = ca.to_srgb(ca.to_linear(mapped)*[1.2,.85,1.1]+[.01,.01,-.005])
        original = close.copy()
        images = {'long.jpg':long,'mid.jpg':long,'close.jpg':close}
        es = np.repeat(np.eye(4)[None,:3],3,axis=0)
        ks = np.stack([kl,kl,kc])
        with tempfile.TemporaryDirectory() as tmp:
            adjusted,stats = ca.align_close_lighting(images,es,ks,{},tmp)
            self.assertEqual(stats['status'],'applied')
            self.assertTrue((Path(tmp)/'close_lighting_adjusted.png').exists())
            before = np.abs(close.astype(float)-mapped).mean()
            after = np.abs(adjusted['close.jpg'].astype(float)-mapped).mean()
            self.assertLess(after, before*.2)
        np.testing.assert_array_equal(close,original)
        self.assertIs(adjusted['mid.jpg'],long)

    def test_extended_endpoint_centers_close_ray_with_offcenter_calibration(self):
        k = np.array([[500.,7.,280],[0,510.,170],[0,0,1]])
        ks = np.stack([k,k.copy()]); ks[-1,:2,:2] *= 3
        original = ks.copy()
        hw = (480,640)
        center = np.array([320.,240.,1.])
        extended = pc.extend_zoom_endpoint(ks,hw,1.25)
        np.testing.assert_array_equal(ks,original)
        np.testing.assert_array_equal(extended[0],ks[0])
        np.testing.assert_allclose(extended[-1,:2,:2],ks[-1,:2,:2]*1.25)
        # Project the exact ray through close's image center, including skew and
        # off-center principal point. It must remain in the middle after zoom.
        ray = np.linalg.solve(ks[-1],center)
        uv = extended[-1]@ray
        np.testing.assert_allclose(uv/uv[2],center)
        np.testing.assert_allclose(extended[-1,:2,2],1.25*ks[-1,:2,2]-.25*center[:2])
        e = np.repeat(np.eye(4)[None,:3],2,axis=0)
        poses,path_ks = pc.zoom_path(e,extended,11)
        np.testing.assert_allclose(poses,np.repeat(e[:1],11,axis=0))
        np.testing.assert_allclose(path_ks[-1],extended[-1])
        np.testing.assert_allclose(pc.extend_zoom_endpoint(ks,hw,1.),ks)
        with self.assertRaises(ValueError):
            pc.extend_zoom_endpoint(ks,hw,float('nan'))
        with self.assertRaises(ValueError):
            pc.extend_zoom_endpoint(ks,(0,640))
