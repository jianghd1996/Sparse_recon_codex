"""Numerical regressions on torch CPU; also exercise CUDA when available."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"DA3/src"))
pc = importlib.import_module("depth_anything_3.utils.depth_pointcloud")
gpu = importlib.import_module("depth_anything_3.utils.pointcloud_gpu")


class PointGPURegressionTest(unittest.TestCase):
    def compare(self,device):
        rng = np.random.default_rng(43)
        z = rng.uniform(1,10,1500).astype(np.float32)
        u = rng.integers(-2,34,1500).astype(np.float32)+.2
        v = rng.integers(-2,26,1500).astype(np.float32)+.2
        k = np.array([[24.,0,13.2],[0,26.,9.1],[0,0,1.]],np.float32)
        camera = np.column_stack([(u-k[0,2])/k[0,0]*z,(v-k[1,2])/k[1,1]*z,z])
        r = Rotation.from_rotvec([.02,-.01,.03]).as_matrix().astype(np.float32)
        e = np.column_stack([r,np.array([.1,.2,.3],np.float32)])
        points = ((camera-e[:,3])@r).astype(np.float32)
        colors = rng.integers(0,256,(len(points),3),dtype=np.uint8)
        renderer = gpu.TorchPointRenderer(points,colors,device=device,chunk_size=211)
        pointer = renderer.points.data_ptr()
        try:
            for radius in [0,1,2]:
                expected,expected_z = pc.render_points(points,colors,e,k,(24,32),radius)
                actual,actual_z = renderer.render(e,k,(24,32),radius)
                np.testing.assert_array_equal(actual,expected)
                np.testing.assert_allclose(actual_z,expected_z,rtol=1e-5,atol=1e-5)
                self.assertEqual(renderer.points.data_ptr(),pointer)  # no repeated scene uploads
            image,depth = renderer.render(e,k,(24,32),download_depth=False)
            self.assertIsNone(depth)
            self.assertEqual(image.shape,(24,32,3))
        finally:
            renderer.close()
        with self.assertRaises(RuntimeError):
            renderer.render(e,k,(24,32))

    def test_torch_matches_numpy_on_cpu(self):
        self.compare("cpu")

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA not available in test environment")
    def test_cuda_matches_numpy(self):
        self.compare("cuda")

    def test_occlusion_ties_invalid_points_and_pixel_borders_across_chunks(self):
        points = np.array([[0,0,5],[0,0,2],[0,0,2],[0,0,-1],[np.nan,0,1],
                           [-2,0,2]],np.float32)
        colors = np.array([[255,0,0],[0,255,0],[0,0,255],[255,255,255],
                           [255,255,255],[128,128,128]],np.uint8)
        k = np.array([[2,0,2],[0,2,2],[0,0,1]],np.float32)
        e = np.eye(4,dtype=np.float32)[:3]
        renderer = gpu.TorchPointRenderer(points,colors,device="cpu",chunk_size=1)
        try:
            expected,z = pc.render_points(points,colors,e,k,(5,5),radius=1)
            image,depth = renderer.render(e,k,(5,5),radius=1)
            np.testing.assert_array_equal(image,expected)
            np.testing.assert_allclose(depth,z)
            np.testing.assert_array_equal(image[2,2],[0,0,255])
            original_depth = depth.copy()
            renderer.render(e,k,(7,9),radius=0)
            np.testing.assert_array_equal(depth,original_depth)  # cache cannot mutate downloaded depth
        finally:
            renderer.close()

    def test_empty_cloud_and_no_silent_cpu_fallback(self):
        points = np.empty((0,3),np.float32)
        colors = np.empty((0,3),np.uint8)
        renderer = gpu.TorchPointRenderer(points,colors,device="cpu")
        try:
            image,depth = renderer.render(np.eye(4)[:3],np.eye(3),(3,4))
            self.assertFalse(image.any())
            self.assertTrue(np.isinf(depth).all())
        finally:
            renderer.close()
        with patch.object(torch.cuda,"is_available",return_value=False):
            with self.assertRaisesRegex(RuntimeError,"requires CUDA"):
                gpu.TorchPointRenderer(points,colors)


if __name__ == "__main__":
    unittest.main()
