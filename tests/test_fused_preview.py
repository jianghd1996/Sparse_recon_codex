import contextlib
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import cv2
from PIL import Image
import test_long_geometry as fixtures

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "fused_preview", ROOT/"DA3/src/depth_anything_3/utils/fused_preview.py")
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)


class FusedPreviewTest(unittest.TestCase):
    def prediction(self):
        fixture = fixtures.LongGeometryTest()
        fixture.setUp()
        return fixture.make_prediction()

    def test_long_mid_camera_path_needs_no_close(self):
        cameras = np.tile(np.eye(4)[:3],(2,1,1))
        ks = np.tile(np.eye(3),(2,1,1))
        ks[1,:2,:2] *= 2
        poses,calibrations = preview.long_to_close_path(
            cameras,ks,["long.jpg","mid.jpg"],5,end_name="mid.jpg")
        self.assertEqual(len(poses),5)
        np.testing.assert_allclose(calibrations[0],ks[0])
        np.testing.assert_allclose(calibrations[-1],ks[1])

    def test_six_renders_files_metrics_and_metric_camera_scale(self):
        prediction = self.prediction()
        before = copy.copy(prediction.gaussians)
        after = prediction.gaussians
        after.harmonics = after.harmonics.clone() + 1
        cameras = np.tile(prediction.extrinsics[0], (3,1,1))
        cameras[:,2,3] = -2
        intrinsics = np.tile(prediction.intrinsics[0], (3,1,1))
        captured = []
        def render(gs, e, k, hw):
            captured.append((gs, e.copy(), k.copy(), hw))
            value = .75 if gs is after else .25
            return np.full((*hw,3), value), np.full((*hw,1), .8)
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for name in ["long.jpg", "mid.jpg", "close.jpg"]:
                path = Path(temp)/name
                Image.new("RGB", (20,16), (80,90,100)).save(path)
                paths.append(str(path))
            report = preview.render_fused_previews(
                before, after, cameras, intrinsics, paths, (8,10), 2,
                Path(temp)/"preview", rasterize=render)
            self.assertEqual(len(captured), 6)
            self.assertEqual(report["gaussian_count_before"], report["gaussian_count_after"])
            self.assertFalse(report["pruning"])
            self.assertEqual(report["opacity_boost"], 1)
            for name in ["long", "mid", "close"]:
                self.assertEqual(report["views"][name]["alpha_max_abs_difference"], 0)
                for suffix in ["", "_before", "_alpha", "_compare"]:
                    with Image.open(Path(temp)/"preview"/f"{name}{suffix}.png") as image:
                        self.assertEqual(image.size, (30,32) if suffix == "_compare" else (10,8))
                with Image.open(Path(temp)/"preview"/f"{name}.png") as image:
                    np.testing.assert_allclose(np.asarray(image), 191, atol=1)
            self.assertEqual(json.loads((Path(temp)/"preview"/"preview_stats.json").read_text()),
                             report)
        np.testing.assert_allclose(captured[0][1][:,3], [0,0,-1])
        np.testing.assert_allclose(cameras[:,2,3], -2)  # no mutation of exported camera metadata
        self.assertIs(captured[0][0], before)
        self.assertIs(captured[1][0], after)

    def test_direct_rasterizer_uses_all_points_raw_opacity_full_sh_and_intrinsics(self):
        gs = self.prediction().gaussians
        gs.opacities[:] = np.linspace(0,1,80)
        captured = {}
        tensor = fixtures.ArrayTensor
        fake_torch = SimpleNamespace(
            float32=np.float32, no_grad=contextlib.nullcontext,
            as_tensor=tensor, zeros=lambda shape, **_:tensor(np.zeros(shape, np.float32)))
        def rasterization(**kwargs):
            captured.update(kwargs)
            # Reproduce the old gsplat CUDA wrapper's background shape check:
            # packed means2d has no camera axis; nonpacked has the view axis.
            image_dims = () if kwargs["packed"] else kwargs["viewmats"].shape[:-2]
            background = kwargs.get("backgrounds")
            if background is not None:
                assert background.shape == image_dims + (3,), background.shape
            h, w = kwargs["height"], kwargs["width"]
            return tensor(np.zeros((1,h,w,3))), tensor(np.full((1,h,w,1),.5)), {}
        with patch.dict(sys.modules, {"torch":fake_torch,
                                     "gsplat":SimpleNamespace(rasterization=rasterization)}):
            k = np.array([[12.,0,3.2], [0,13.,2.1], [0,0,1.]])
            e = np.eye(4)[:3]
            color, alpha = preview._rasterize_camera(gs, e, k, (8,10))
        self.assertEqual(captured["means"].shape, (80,3))
        self.assertEqual(captured["colors"].shape, (80,4,3))
        self.assertEqual(captured["sh_degree"], 1)
        self.assertFalse(captured["packed"])
        self.assertIsNone(captured["backgrounds"])
        np.testing.assert_allclose(captured["Ks"][0], k)  # no forced centered principal point
        np.testing.assert_allclose(captured["opacities"], np.clip(gs.opacities[0],1e-6,1-1e-6))
        np.testing.assert_allclose(captured["scales"], gs.scales[0])
        np.testing.assert_allclose(captured["quats"], gs.rotations[0])
        np.testing.assert_allclose(captured["viewmats"][0], np.eye(4))
        self.assertEqual(color.shape, (8,10,3))
        self.assertEqual(alpha.shape, (8,10,1))

    def test_long_to_close_video_endpoint_cameras_and_streamed_mp4(self):
        gs = self.prediction().gaussians
        cameras = np.tile(np.eye(4)[:3],(3,1,1))
        cameras[:,2,3] = -2
        ks = np.tile(np.array([[12.,0,5],[0,13.,4],[0,0,1.]]),(3,1,1))
        ks[0,:2,:2] *= 3  # close, long, mid
        ks[2,:2,:2] *= 2
        names = ["close.jpg","long.jpg","mid.jpg"]
        captured = []
        def render(scene,pose,k,hw):
            self.assertIs(scene,gs)
            captured.append((pose.copy(),k.copy()))
            return np.full((*hw,3),.4),np.ones((*hw,1))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"fused_long_to_close.mp4"
            returned = preview.render_long_to_close_video(
                gs,cameras,ks,names,(9,11),2,path,frame_count=5,fps=24,rasterize=render)
            self.assertEqual(returned,str(path))
            camera_path = json.loads(path.with_suffix(".json").read_text())
            self.assertEqual(camera_path["frame_count"],5)
            self.assertEqual(camera_path["fps"],24)
            capture = cv2.VideoCapture(str(path))
            try:
                frames = []
                while True:
                    ok,frame = capture.read()
                    if not ok:
                        break
                    frames.append(frame)
            finally:
                capture.release()
            self.assertEqual(len(frames),5)
            self.assertEqual(frames[0].shape,(10,12,3))  # odd sizes padded, K not stretched
        np.testing.assert_allclose(captured[0][1],ks[1])
        np.testing.assert_allclose(captured[-1][1],ks[0])
        np.testing.assert_allclose(captured[2][1],(ks[1]+ks[0])/2)
        np.testing.assert_allclose(captured[0][0][:,3],[0,0,-1])
        np.testing.assert_allclose(cameras[:,2,3],-2)

    def test_preview_accepts_added_points_and_reports_growth(self):
        prediction = self.prediction()
        before = prediction.gaussians
        after = copy.copy(before)
        for key in ["means","scales","rotations","harmonics","opacities"]:
            tensor = getattr(before,key)
            setattr(after,key,fixtures.ArrayTensor(np.concatenate([tensor,tensor],axis=1)))
        cameras = np.tile(prediction.extrinsics[0],(3,1,1))
        ks = np.tile(prediction.intrinsics[0],(3,1,1))
        def render(gs,e,k,hw):
            return np.zeros((*hw,3)),np.ones((*hw,1))
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for name in ["long.jpg","mid.jpg","close.jpg"]:
                path = Path(temp)/name
                Image.new("RGB",(10,8)).save(path)
                paths.append(str(path))
            report = preview.render_fused_previews(before,after,cameras,ks,paths,
                                                   (8,10),None,temp,rasterize=render)
        self.assertEqual(report["gaussian_count_before"],80)
        self.assertEqual(report["gaussian_count_after"],160)


if __name__ == "__main__":
    unittest.main()
