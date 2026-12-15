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


if __name__ == "__main__":
    unittest.main()
