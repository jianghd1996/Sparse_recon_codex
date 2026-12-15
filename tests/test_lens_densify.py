import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import test_long_geometry as fixtures

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"DA3/src"))
dense = importlib.import_module("depth_anything_3.utils.lens_densify")


class LensDensifyTest(unittest.TestCase):
    def scene(self, jump=False):
        h,w = 16,20
        k = np.array([[20.,0,9.5],[0,20.,7.5],[0,0,1.]])
        y,x = np.indices((h,w))
        z = np.full((h,w),4.)
        if jump:
            z[:,w//2:] = 2.
        points = np.stack([(x-9.5)/20*z,(y-7.5)/20*z,z],axis=-1).reshape(-1,3)
        count = h*w
        attrs = dict(means=points,scales=np.full((count,3),.12),
                     rotations=np.tile([1.,0,0,0],(count,1)),
                     harmonics=np.zeros((count,3,4)),opacities=np.full(count,.8))
        ks = np.tile(k,(3,1,1))
        ks[:,:2,:] *= 4  # input images are 80x64, base grid is 20x16
        ks[0,:2,:2] *= 4  # close
        ks[2,:2,:2] *= 2  # mid
        # K's principal point scales with image size, not zoom.
        images = {name:np.full((64,80,3),value,np.uint8) for name,value in [
            ("close.jpg",220),("long.jpg",60),("mid.jpg",140)]}
        es = np.tile(np.eye(4)[:3],(3,1,1))
        return attrs,(h,w),es,ks,images

    def test_adds_smaller_points_on_same_surface_and_fades_only_covered_coarse_points(self):
        args = self.scene()
        originals = {k:v.copy() for k,v in args[0].items()}
        with patch.object(dense,"MAX_NEW_PER_LENS",1000),patch.object(dense,"MAX_NEW_TOTAL",1500):
            output,stats = dense.densify_arrays(*args)
        self.assertGreater(stats["output_points"],stats["base_points"])
        self.assertLessEqual(stats["output_points"],stats["base_points"]+1500)
        self.assertGreater(stats["lenses"]["mid.jpg"]["added_points"],0)
        self.assertGreater(stats["lenses"]["close.jpg"]["added_points"],0)
        n = stats["base_points"]
        np.testing.assert_allclose(output["means"][:,2],4)
        self.assertTrue((output["scales"][n:] < .12).all())
        self.assertEqual(output["opacities"][0],.8)  # outside both zoom regions
        self.assertTrue((output["opacities"][:n] < .8).any())
        self.assertTrue((output["opacities"] >= 0).all())
        self.assertTrue((output["opacities"] <= 1).all())
        for key,original in originals.items():
            np.testing.assert_array_equal(args[0][key],original)
        for value in output.values():
            self.assertEqual(len(value),stats["output_points"])

    def test_no_new_depth_between_foreground_and_background(self):
        args = self.scene(jump=True)
        output,stats = dense.densify_arrays(*args)
        self.assertGreater(sum(s["depth_edge_rejected"] for s in stats["lenses"].values()),0)
        self.assertGreater(stats["output_points"],stats["base_points"])
        z = output["means"][stats["base_points"]:,2]
        self.assertTrue((np.isclose(z,2) | np.isclose(z,4)).all())

    def test_world_scale_and_camera_center_invariance(self):
        args = self.scene()
        original,stats = dense.densify_arrays(*args)
        attrs,hw,es,ks,images = self.scene()
        shift = np.array([1.,-2.,.3])
        attrs["means"] = attrs["means"]*3+shift
        attrs["scales"] *= 3
        es[:,:,3] = -shift
        result,scaled_stats = dense.densify_arrays(attrs,hw,es,ks,images)
        self.assertEqual(stats["output_points"],scaled_stats["output_points"])
        np.testing.assert_allclose(result["means"],original["means"]*3+shift,atol=1e-6)
        np.testing.assert_allclose(result["scales"],original["scales"]*3,atol=1e-6)
        np.testing.assert_allclose(result["opacities"],original["opacities"],atol=1e-6)

    def test_zero_budget_does_not_fade_or_add_points(self):
        args = self.scene()
        with patch.object(dense,"MAX_NEW_TOTAL",0):
            output,stats = dense.densify_arrays(*args)
        self.assertEqual(stats["output_points"],stats["base_points"])
        for key in output:
            np.testing.assert_array_equal(output[key],args[0][key])

    def test_long_mid_only_has_no_close_samples(self):
        attrs,hw,cameras,ks,images = self.scene()
        images.pop("close.jpg")
        result,stats = dense.densify_arrays(attrs,hw,cameras[1:],ks[1:],images)
        self.assertEqual(list(stats["lenses"]),["mid.jpg"])
        self.assertGreater(len(result["means"]),len(attrs["means"]))

    def test_tensor_adapter_keeps_colmap_grid_and_exports_all_added_points(self):
        fixture = fixtures.LongGeometryTest()
        fixture.setUp()
        prediction = fixture.make_prediction()
        gs = prediction.gaussians
        original = {key:np.asarray(getattr(gs,key)).copy()
                    for key in ["means","scales","rotations","harmonics","opacities"]}
        cameras = np.tile(prediction.extrinsics[0],(3,1,1))
        ks = np.tile(prediction.intrinsics[0],(3,1,1))
        ks[0,:2,:2] *= 4
        ks[2,:2,:2] *= 2
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for name in ["close.jpg","long.jpg","mid.jpg"]:
                path = Path(temp)/name
                Image.new("RGB",(80,64),(120,130,140)).save(path)
                paths.append(str(path))
            result,stats = dense.densify_lens_gaussians(prediction,cameras,ks,paths,temp)
            self.assertGreater(result.means.shape[1],80)
            self.assertEqual(result.means.shape[1],stats["output_points"])
            self.assertEqual(prediction.gaussians.means.shape[1],80)  # original COLMAP grid preserved
            self.assertTrue((Path(temp)/"densification.json").is_file())
            path = Path(temp)/"dense.ply"
            fixtures.lg.save_fused_gaussians(result,path)
            header = path.read_bytes().split(b"end_header\n",1)[0]
            self.assertIn(f"element vertex {stats['output_points']}".encode(),header)
        for key,values in original.items():
            np.testing.assert_array_equal(getattr(gs,key),values)


if __name__ == "__main__":
    unittest.main()
