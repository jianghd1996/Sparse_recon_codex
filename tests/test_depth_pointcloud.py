import ast
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"DA3/src"))
pc = importlib.import_module("depth_anything_3.utils.depth_pointcloud")


class DepthPointCloudTest(unittest.TestCase):
    def test_render_size_fits_1080p_without_aspect_distortion(self):
        for source,expected in [((2160,3840),(1080,1920)),((3840,2160),(1920,1080)),
                                ((3000,4000),(1080,1440)),((2160,2160),(1080,1080)),
                                ((480,640),(480,640))]:
            self.assertEqual(pc.fit_render_hw(source),expected)
            self.assertAlmostEqual(source[1]/source[0],expected[1]/expected[0],places=5)
    def test_video_canvas_does_not_upscale_any_input(self):
        self.assertEqual(pc.fit_video_hw([(720,1280)]*3),(720,1280))
        self.assertEqual(pc.fit_video_hw([(2160,3840),(1080,1920),(720,1280)]),(720,1280))
        self.assertEqual(pc.fit_video_hw([(3840,2160),(1280,720)]),(1280,720))
        self.assertEqual(pc.fit_video_hw([(2160,3840)]*3),(1080,1920))
        with self.assertRaises(ValueError):
            pc.fit_video_hw([])

    def test_native_depth_upsampling_keeps_edges_holes_and_intrinsic_geometry(self):
        y,x = np.indices((4,5))
        depth = (4+x*.01+y*.01).astype(np.float32)
        native = pc.upsample_depth(depth,(8,15))
        self.assertEqual(native.shape,(8,15))
        self.assertAlmostEqual(native[1,3],4.015,places=5)
        k = np.array([[8.,0,2],[0,9.,1.5],[0,0,1.]])
        native_k = pc.resize_intrinsics(k,(4,5),(8,15))
        low_uv = np.array([[1.,1.],[3.,2.]])
        high_uv = low_uv*[3,2]
        z = depth[low_uv[:,1].astype(int),low_uv[:,0].astype(int)]
        e = np.eye(4)[:3]
        np.testing.assert_allclose(pc.unproject(low_uv,z,k,e),
                                   pc.unproject(high_uv,z,native_k,e))
        depth[:,:2] = 2.
        depth[:,2:] = 20.
        depth[1,0] = np.nan
        up = pc.upsample_depth(depth,(8,15))
        self.assertTrue(np.isnan(up[2,0]))
        valid = up[np.isfinite(up)]
        self.assertTrue((np.isclose(valid,2)|np.isclose(valid,20)).all())
    def test_close_alignment_composes_through_mid_with_same_optical_center(self):
        images = {name:np.full((8,8,3),value,np.uint8)
                  for name,value in [("long.jpg",1),("mid.jpg",2),("close.jpg",3)]}
        k = np.array([[500.,0,320],[0,510.,240],[0,0,1.]])
        km,kc = k.copy(),k.copy()
        km[:2,:2] *= 2
        kc[:2,:2] *= 4
        e = np.column_stack([Rotation.from_rotvec([.1,.02,-.03]).as_matrix(),[1.,2.,3.]])
        r1 = Rotation.from_rotvec([.02,.01,0]).as_matrix()
        r2 = Rotation.from_rotvec([0,.01,.03]).as_matrix()
        def match(source,target,source_k):
            pair = int(source[0,0,0]),int(target[0,0,0])
            if pair == (1,2):
                return km,r1,dict(inliers=40)
            if pair == (1,3):
                raise ValueError("Only 0 mutual SIFT matches; need 20")
            self.assertEqual(pair,(2,3))
            np.testing.assert_allclose(source_k,km)
            return kc,r2,dict(inliers=50)
        with patch.object(pc,"match_lens",side_effect=match):
            cameras,ks,stats = pc.calibrate_lenses(images,e,k)
        np.testing.assert_allclose(cameras[2],r2@r1@e)
        np.testing.assert_allclose(ks[2],kc)
        self.assertEqual(stats["close.jpg"]["path"],["long.jpg","mid.jpg","close.jpg"])
        np.testing.assert_allclose(stats["close.jpg"]["homography_long_to_target"],
                                   kc@r2@r1@np.linalg.inv(k))
        centers = [-camera[:,:3].T@camera[:,3] for camera in cameras]
        np.testing.assert_allclose(centers,np.tile(centers[0],(3,1)),atol=1e-10)
        json.dumps(stats)  # diagnostics contain no circular references

    def test_mid_can_be_reached_via_close_and_failed_pairs_are_not_guessed(self):
        images = {name:np.full((8,8,3),value,np.uint8)
                  for name,value in [("long.jpg",1),("mid.jpg",2),("close.jpg",3)]}
        k,e = np.eye(3),np.eye(4)[:3]
        def match(source,target,source_k):
            if (int(source[0,0,0]),int(target[0,0,0])) == (1,2):
                raise ValueError("no matches")
            return source_k,np.eye(3),{}
        with patch.object(pc,"match_lens",side_effect=match):
            _,_,stats = pc.calibrate_lenses(images,e,k)
        self.assertEqual(stats["mid.jpg"]["path"],["long.jpg","close.jpg","mid.jpg"])
        with patch.object(pc,"match_lens",side_effect=ValueError("no matches")):
            with self.assertRaises(pc.LensAlignmentError) as caught:
                pc.calibrate_lenses(images,e,k)
        self.assertEqual(len(caught.exception.diagnostics["attempts"]),2)
        self.assertIn("long.jpg -> mid.jpg",str(caught.exception))
        self.assertIn("long.jpg -> close.jpg",str(caught.exception))

    def scene(self,depth=None,three_lenses=False):
        depth = np.full((8,10),4.) if depth is None else depth
        k = np.array([[8.,0,4.5],[0,8.,3.5],[0,0,1.]])
        ks = np.tile(k,(2,1,1))
        ks[:,:2,:] *= 8
        ks[1,:2,:2] *= 2
        images = {"long.jpg":np.full((64,80,3),[255,0,0],np.uint8),
                  "mid.jpg":np.full((64,80,3),[0,0,255],np.uint8)}
        cameras = np.tile(np.eye(4)[:3],(2,1,1))
        if three_lenses:
            close_k = ks[0].copy()
            close_k[:2,:2] *= 4
            ks = np.concatenate([ks,close_k[None]])
            cameras = np.concatenate([cameras,cameras[:1]])
            images["close.jpg"] = np.full((64,80,3),[0,255,0],np.uint8)
        return depth,k,cameras,ks,images

    def test_backprojection_reprojection_uses_z_not_ray_distance(self):
        k = np.array([[2.,0,1],[0,4.,2],[0,0,1.]])
        uv = np.array([[1.,2],[7,6],[-3,4]])
        z = np.array([2.,5.,7.])
        rotation = Rotation.from_rotvec([.1,-.2,.05]).as_matrix()
        e = np.column_stack([rotation,np.array([1.,2.,3.])])
        points = pc.unproject(uv,z,k,e)
        projected,depth = pc.project(points,e,k)
        np.testing.assert_allclose(projected,uv,atol=1e-10)
        np.testing.assert_allclose(depth,z,atol=1e-10)
        camera = points @ rotation.T + e[:,3]
        self.assertGreater(np.linalg.norm(camera[1]),z[1])

    def test_plain_pixel_colors_and_mid_surface_points(self):
        baseline,original,fused,colors,stats = pc.build_cloud(*self.scene())
        self.assertEqual(len(baseline),80)
        self.assertGreater(len(fused),80)
        self.assertEqual(len(fused),stats["total_points"])
        np.testing.assert_allclose(fused[:,2],4)
        np.testing.assert_array_equal(original,np.tile([255,0,0],(80,1)))
        self.assertTrue((colors == [0,0,255]).all(1).any())
        self.assertTrue((colors == [255,0,0]).all(1).any())

    def test_close_adds_points_and_color_without_mutating_mid_stage(self):
        scene = self.scene(three_lenses=True)
        baseline,original,points,colors,stats,stages = pc.build_cloud(*scene,return_stages=True)
        mid_points,mid_colors = stages["mid"]
        radii = stages["_world_radii"]
        self.assertEqual(len(radii["long"]),len(baseline))
        self.assertEqual(len(radii["mid"]),len(mid_points))
        self.assertEqual(len(radii["close"]),len(points))
        self.assertTrue((radii["close"] > 0).all())
        self.assertGreater(stats["mid_points"],0)
        self.assertGreater(stats["close_points"],0)
        self.assertGreater(stats["removed_mid_coarse_points"],0)
        self.assertGreater(stats["removed_close_coarse_points"],0)
        self.assertEqual(stats["total_points"],len(baseline)+stats["mid_points"]+stats["close_points"]
                         -stats["removed_mid_coarse_points"]-stats["removed_close_coarse_points"])
        self.assertEqual(len(mid_points),len(baseline)+stats["mid_points"]-stats["removed_mid_coarse_points"])
        source_ids = stages["_source_ids"]["close"]
        old_uv,_ = pc.project(points[source_ids < 2],scene[2][2],scene[3][2])
        self.assertFalse((pc._feather(old_uv,scene[4]["close.jpg"].shape[:2]) >= 1-1e-6).any())
        self.assertTrue((mid_colors == [0,0,255]).all(1).any())
        self.assertFalse((mid_colors == [0,255,0]).all(1).any())
        self.assertTrue((colors == [0,255,0]).all(1).any())
        self.assertTrue((colors == [0,0,255]).all(1).any())
        np.testing.assert_allclose(points[:,2],4)
        # The retained two-lens stage is identical to a separate two-lens build.
        two = self.scene()
        _,_,reference,reference_rgb,_ = pc.build_cloud(*two)
        np.testing.assert_array_equal(mid_points,reference)
        np.testing.assert_array_equal(mid_colors,reference_rgb)

    def test_close_depth_edges_remain_on_source_surfaces(self):
        depth = np.full((8,10),4.)
        depth[:,:5] = 2.
        result = pc.build_cloud(*self.scene(depth=depth,three_lenses=True))
        points,stats = result[2],result[4]
        self.assertTrue((np.isclose(points[:,2],2)|np.isclose(points[:,2],4)).all())
        self.assertGreater(stats["lenses"]["close"]["nearest_depth_fallback_pixels"],0)

    def test_replacement_keeps_borders_missing_samples_and_different_depth_surfaces(self):
        points = np.array([[4.5,4.5,1.],[2.5,2.5,1.],[.1,5,1.],[5,5,2.]])
        depth = np.ones((5,5))
        depth[2,2] = np.inf
        remove = pc.replacement_mask(points,np.eye(4)[:3],np.eye(3),(10,10),(5,5),2,depth)
        np.testing.assert_array_equal(remove,[False,True,False,False])
        exclusive = pc.replacement_mask(points,np.eye(4)[:3],np.eye(3),(10,10),(5,5),2,
                                        depth,exclusive=True)
        np.testing.assert_array_equal(exclusive,[False,True,False,True])
        remove = pc.replacement_mask(points,np.eye(4)[:3],np.eye(3),(10,10),(5,5),2,
                                      np.full((5,5),np.inf))
        self.assertFalse(remove.any())

    def test_invalid_depth_is_excluded_and_discontinuities_not_interpolated(self):
        depth,k,cameras,ks,images = self.scene()
        depth[:,:5] = 2
        depth[0,0] = np.nan
        depth[0,1] = 0
        baseline,_,fused,_,stats = pc.build_cloud(depth,k,cameras,ks,images)
        self.assertEqual(len(baseline),78)
        self.assertEqual(stats["invalid_long_depth"],2)
        new_z = fused[len(baseline):,2]
        self.assertTrue((np.isclose(new_z,2) | np.isclose(new_z,4)).all())
        self.assertGreater(stats["rejected_mid_samples"],0)

    def test_binary_ply_is_xyzrgb_without_gaussian_fields(self):
        points = np.array([[1.,2.,3.],[-1.,4.,5.]],np.float32)
        colors = np.array([[1,2,3],[254,128,0]],np.uint8)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"cloud.ply"
            pc.save_xyzrgb(points,colors,path)
            header,payload = path.read_bytes().split(b"end_header\n",1)
        self.assertNotIn(b"opacity",header)
        self.assertNotIn(b"f_dc",header)
        dtype = [(n,"<f4") for n in ("x","y","z")] + [(n,"u1") for n in ("red","green","blue")]
        vertices = np.frombuffer(payload,dtype=dtype)
        self.assertEqual(len(vertices),2)
        for i,n in enumerate(("x","y","z")):
            np.testing.assert_array_equal(vertices[n],points[:,i])
        for i,n in enumerate(("red","green","blue")):
            np.testing.assert_array_equal(vertices[n],colors[:,i])

    def test_z_buffer_nearest_wins_then_mid_wins_exact_depth_ties(self):
        points = np.array([[0,0,5.],[0,0,2.],[0,0,-1.],[0,0,2.]])
        colors = np.array([[255,0,0],[0,255,0],[255,255,255],[0,0,255]],np.uint8)
        e = np.eye(4)[:3]
        k = np.array([[2.,0,2],[0,2.,2],[0,0,1.]])
        image,depth = pc.render_points(points,colors,e,k,(5,5),radius=0)
        np.testing.assert_array_equal(image[2,2],[0,0,255])
        self.assertEqual(depth[2,2],2)
        self.assertEqual(np.isfinite(depth).sum(),1)
        image,depth = pc.render_points(points,colors,e,k,(5,5),radius=1)
        self.assertEqual(np.isfinite(depth).sum(),9)
        self.assertTrue(np.isinf(depth[0,0]))

    def test_full_depth_only_outputs_and_real_video_roundtrip(self):
        depth,k,cameras,ks,images = self.scene(three_lenses=True)
        images["mid.jpg"] = cv2.resize(images["mid.jpg"],(48,40))
        images["close.jpg"] = cv2.resize(images["close.jpg"],(32,24))
        # Depth and translation already share metric scale. A bogus Gaussian scale
        # conversion would place points at a different world-space origin.
        e = np.eye(4)[:3]
        e[:,3] = [0,0,-3]
        prediction = SimpleNamespace(depth=depth[None],intrinsics=k[None],extrinsics=e[None],
                                     is_metric=True,scale_factor=7.)
        # No gaussians attribute exists: the complete pipeline must work without it.
        def match(base,target,base_k):
            mid_k = pc.resize_intrinsics(base_k,base.shape[:2],target.shape[:2])
            mid_k[:2,:2] *= 4 if target[0,0,1] > 100 else 2
            return mid_k,np.eye(3),dict(inliers=80,matches=90,median_error_px=.1)
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for name,image in images.items():
                path = Path(temp)/name
                Image.fromarray(image).save(path)
                paths.append(str(path))
            with patch.object(pc,"match_lens",side_effect=match):
                stats = pc.run_depth_pointcloud(prediction,paths,Path(temp)/"output",frame_count=5,render_device="cpu",
                                                close_prediction=SimpleNamespace(
                                                    depth=np.full((1,24,32),2.),intrinsics=k[None]))
            out = Path(temp)/"output"
            for name in ["long_only.ply","long_mid.ply","long_mid_close.ply","long_depth.npy","long_depth_native.npy","long_depth.png",
                         "long_to_close.mp4","long_to_close.json","long_to_close_alpha.mp4",
                         "long_to_close_alpha.json","pointcloud_stats.json"]:
                self.assertTrue((out/name).is_file(),name)
            for name in ["long","mid","close"]:
                self.assertTrue((out/"preview"/f"{name}_compare.png").is_file())
                self.assertTrue((out/"preview"/f"{name}_sources.png").is_file())
                with Image.open(out/"preview"/f"{name}.png") as rendered:
                    self.assertEqual(rendered.size,images[name+".jpg"].shape[1::-1])
            self.assertFalse(stats["infer_gs"])
            self.assertEqual(stats["render_backend"],"torch_scatter")
            self.assertEqual(stats["render_device"],"cpu")
            self.assertEqual(stats["input_names"],["long.jpg","mid.jpg","close.jpg"])
            self.assertEqual(stats["extrinsics"][0][2][3],-3)
            capture = cv2.VideoCapture(str(out/"long_to_close.mp4"))
            count = 0
            try:
                while True:
                    ok,frame = capture.read()
                    if not ok:
                        break
                    self.assertEqual(frame.shape[:2],tuple(stats["video_hw"]))
                    count += 1
            finally:
                capture.release()
            self.assertEqual(count,9)  # original 5-frame path now plays about 2x slower
            np.testing.assert_allclose(np.load(out/"long_depth.npy"),depth)
            self.assertEqual(np.load(out/"long_depth_native.npy").shape,(64,80))
            self.assertEqual(stats["long_points"],64*80)
            self.assertEqual(stats["depth_hw"],list(depth.shape))
            self.assertEqual(stats["native_depth_hw"],[64,80])
            self.assertEqual(stats["video_frames"],9)
            self.assertEqual(stats["close_depth_guidance"]["status"],"guidance_only")
            self.assertFalse(stats["close_depth_guidance"]["scale_fitting"])
            self.assertEqual(stats["lenses"]["close"]["own_depth_pixels"],0)
            self.assertEqual(stats["close_sample_step"],1)
            for artifact in ["close_depth.npy","close_depth_native.npy","close_depth_edges.png",
                             "close_depth_guidance.json","close_depth_guidance.png"]:
                self.assertTrue((out/artifact).is_file(),artifact)
            camera_path = json.loads((out/"long_to_close.json").read_text())
            native_k = pc.resize_intrinsics(k,depth.shape,(64,80))
            video_k = pc.resize_intrinsics(native_k,(64,80),stats["video_hw"])
            self.assertEqual(stats["video_hw"],[24,30])
            np.testing.assert_allclose(camera_path["intrinsics"][0],video_k)
            np.testing.assert_allclose(np.array(camera_path["intrinsics"][-1])[:2,:2],video_k[:2,:2]*4*pc.VIDEO_END_ZOOM)


if __name__ == "__main__":
    unittest.main()
