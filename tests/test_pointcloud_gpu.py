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
    def test_fine_region_prevents_coarse_disk_leak_but_preserves_real_foreground(self):
        target_k = np.array([[2.,0,4],[0,2.,4],[0,0,1]],np.float32)
        source_k = np.array([[2.,0,2],[0,2.,2],[0,0,1]],np.float32)
        e = np.eye(4,dtype=np.float32)[:3]
        colors = np.array([[255,0,0],[0,0,255]],np.uint8)
        regions = {2:dict(extrinsic=e,intrinsic=source_k,image_hw=(5,5),feather_fraction=.08)}
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            # Coarse point center is outside the finer camera's interior, but its
            # large disk reaches the center. Close is only 0.1% farther away.
            points = np.array([[-2.,0,2.],[0,0,2.002]],np.float32)
            renderer = gpu.TorchPointRenderer(points,colors,device=device,chunk_size=1,
                world_radii=np.array([5.,5.],np.float32),source_ids=np.array([0,2]),
                replacement_regions=regions,replacement_depth_tolerance=.01)
            try:
                image,depth = renderer.render(e,target_k,(9,9))
                np.testing.assert_array_equal(image[4,4],[0,0,255])
                self.assertAlmostEqual(depth[4,4],2.002,places=5)
                np.testing.assert_array_equal(image[4,2],[255,0,0])  # boundary band
            finally:
                renderer.close()
            # A truly closer surface is not replaced by a background detail layer.
            points = np.array([[0,0,1.],[0,0,2.002]],np.float32)
            renderer = gpu.TorchPointRenderer(points,colors,device=device,
                world_radii=np.array([5.,5.],np.float32),source_ids=np.array([0,2]),
                replacement_regions=regions)
            try:
                image,depth = renderer.render(e,target_k,(9,9))
                np.testing.assert_array_equal(image[4,4],[255,0,0])
                self.assertEqual(depth[4,4],1)
            finally:
                renderer.close()
            # No fine coverage: coarse splats must remain available as fallback.
            points = np.array([[0,0,2.],[100,0,2.002]],np.float32)
            renderer = gpu.TorchPointRenderer(points,colors,device=device,
                world_radii=np.array([5.,5.],np.float32),source_ids=np.array([0,2]),
                replacement_regions=regions)
            try:
                image,_ = renderer.render(e,target_k,(9,9))
                np.testing.assert_array_equal(image[4,4],[255,0,0])
            finally:
                renderer.close()

    def test_exclusive_close_interior_blocks_both_coarse_layers_even_when_nearer(self):
        target_k = np.array([[2.,0,4],[0,2.,4],[0,0,1]],np.float32)
        source_k = np.array([[2.,0,2],[0,2.,2],[0,0,1]],np.float32)
        e = np.eye(4,dtype=np.float32)[:3]
        colors = np.array([[255,0,0],[0,255,0],[0,0,255]],np.uint8)
        regions = {2:dict(extrinsic=e,intrinsic=source_k,image_hw=(5,5),
                          feather_fraction=.08,exclusive=True)}
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for close_x,expected in [(0.,[0,0,255]),(100.,[255,0,0])]:
                # Old disks reach the close center, with depths far beyond the old
                # 1% tolerance. Close must win only where it actually covers core.
                points = np.array([[-1.,0,1.],[-1.,0,1.5],[close_x,0,2.]],np.float32)
                renderer = gpu.TorchPointRenderer(points,colors,device=device,
                    world_radii=np.array([5.,5.,5.],np.float32),
                    source_ids=np.array([0,1,2]),replacement_regions=regions)
                try:
                    image,depth = renderer.render(e,target_k,(9,9))
                    np.testing.assert_array_equal(image[4,4],expected)
                    self.assertEqual(depth[4,4],2 if close_x == 0 else 1)
                    labels = renderer.source_map((9,9))
                    self.assertEqual(labels[4,4],2 if close_x == 0 else 0)
                    self.assertEqual(labels[4,2],0)
                    # Feather border still uses the original nearest-Z rule.
                    np.testing.assert_array_equal(image[4,2],[255,0,0])
                finally:
                    renderer.close()

    def test_world_sized_points_grow_with_focal_length_and_camera_approach(self):
        points = np.array([[0,0,10]],np.float32)
        colors = np.array([[255,0,0]],np.uint8)
        k = np.array([[50,0,16],[0,50,16],[0,0,1]],np.float32)
        e = np.eye(4,dtype=np.float32)[:3]
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            renderer = gpu.TorchPointRenderer(points,colors,device=device,
                                               world_radii=np.array([.4],np.float32))
            try:
                _,far = renderer.render(e,k,(33,33))
                near_camera = e.copy()
                near_camera[2,3] = -5
                _,near = renderer.render(near_camera,k,(33,33))
                zoom_k = k.copy()
                zoom_k[:2,:2] *= 2
                _,zoom = renderer.render(e,zoom_k,(33,33))
                self.assertGreater(np.isfinite(near).sum(),np.isfinite(far).sum())
                np.testing.assert_array_equal(np.isfinite(near),np.isfinite(zoom))
            finally:
                renderer.close()

    def test_adaptive_points_keep_nearest_depth_and_cap_radius(self):
        points = np.array([[0,0,10],[0,0,5]],np.float32)
        colors = np.array([[255,0,0],[0,255,0]],np.uint8)
        k = np.array([[50,0,16],[0,50,16],[0,0,1]],np.float32)
        e = np.eye(4,dtype=np.float32)[:3]
        renderer = gpu.TorchPointRenderer(points,colors,device="cpu",chunk_size=1,
                                           world_radii=np.array([.8,.2],np.float32))
        try:
            image,depth = renderer.render(e,k,(33,33))
            np.testing.assert_array_equal(image[16,16],[0,255,0])
            np.testing.assert_array_equal(image[16,19],[255,0,0])
            self.assertEqual(depth[16,16],5)
        finally:
            renderer.close()
        renderer = gpu.TorchPointRenderer(points[:1],colors[:1],device="cpu",
                                           world_radii=np.array([100.],np.float32))
        try:
            _,depth = renderer.render(e,k,(33,33))
            y,x = np.indices((33,33))
            np.testing.assert_array_equal(np.isfinite(depth),
                                           (x-16)**2+(y-16)**2 <= gpu.MAX_PIXEL_RADIUS**2)
        finally:
            renderer.close()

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
