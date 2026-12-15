"""CPU-only geometry, matching, texture fusion and orchestration regression tests."""
import ast
import copy
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "long_geometry", ROOT / "DA3/src/depth_anything_3/utils/long_geometry.py")
lg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lg)


class ArrayTensor(np.ndarray):
    """Only the tensor surface the CPU orchestration uses, without installing CUDA."""
    def __new__(cls, value, **kwargs):
        return np.asarray(value).view(cls)
    def detach(self):
        return self
    def float(self):
        return self.astype(np.float32).view(type(self))
    def cpu(self):
        return self
    def numpy(self):
        return np.asarray(self)
    def clone(self):
        return self.copy()
    def new_tensor(self, value):
        return ArrayTensor(np.asarray(value, dtype=self.dtype))
    def unsqueeze(self, dim):
        return np.expand_dims(self, dim).view(type(self))
    def contiguous(self):
        return type(self)(np.ascontiguousarray(self))
    def permute(self, *axes):
        return self.transpose(axes).view(type(self))
    def clamp(self, minimum, maximum):
        return np.clip(self, minimum, maximum).view(type(self))
    @property
    def device(self):
        return "cpu"


class LongGeometryTest(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[400., 0, 160], [0, 410., 120], [0, 0, 1]])
        self.e = np.eye(4)[:3]

    def test_same_center_decomposition_with_rotation_and_offset(self):
        target_k = np.array([[900., 0, 147], [0, 922.5, 132], [0, 0, 1]])
        rotation = Rotation.from_rotvec([0.015, -0.03, 0.01]).as_matrix()
        h = target_k @ rotation @ np.linalg.inv(self.k)
        for sign in [1, -3]:
            k, r = lg.decompose_same_center(sign * h, self.k)
            np.testing.assert_allclose(k, target_k, atol=1e-8)
            np.testing.assert_allclose(r, rotation, atol=1e-8)
            base_e = self.e.copy()
            base_e[:, 3] = [0.3, -0.5, 0.9]
            target_e = r @ base_e
            np.testing.assert_allclose(-target_e[:, :3].T @ target_e[:, 3],
                                       -base_e[:, :3].T @ base_e[:, 3], atol=1e-8)

    def test_bad_homography_rejected(self):
        for h in [np.zeros((3, 3)), np.diag([1., 1., np.nan]),
                  np.array([[1., 0.3, 0], [0, 1, 0], [0, 0, 1]])]:
            with self.assertRaises(ValueError):
                lg.decompose_same_center(h, self.k)

    def test_sift_zoom_alignment(self):
        rng = np.random.default_rng(43)
        base = rng.integers(0, 256, (600, 800, 3), dtype=np.uint8)
        base = cv2.GaussianBlur(base, (3, 3), 0.6)
        for _ in range(150):
            center = tuple(rng.integers([0, 0], [800, 600]).tolist())
            cv2.circle(base, center, int(rng.integers(3, 16)), (255, 80, 20), 2)
        k = np.array([[700., 0, 400], [0, 700., 300], [0, 0, 1]])
        expected = np.array([[1050., 0, 390], [0, 1050., 310], [0, 0, 1]])
        h = expected @ np.linalg.inv(k)
        target = cv2.warpPerspective(base, h, (800, 600))
        found, rotation, stats = lg.match_lens(base, target, k)
        np.testing.assert_allclose(found[[0, 1], [0, 1]], [1050, 1050], rtol=0.015)
        self.assertGreater(stats["inliers"], 20)
        self.assertLess(stats["median_error_px"], 1)
        fitted = found @ rotation @ np.linalg.inv(k)
        grid = np.float64([[[350, 250], [450, 350], [300, 300]]])
        np.testing.assert_allclose(cv2.perspectiveTransform(grid, fitted),
                                   cv2.perspectiveTransform(grid, h), atol=1)

    def test_blank_matching_fails_explicitly(self):
        blank = np.zeros((240, 320, 3), np.uint8)
        with self.assertRaises(ValueError):
            lg.match_lens(blank, blank, self.k)

    def test_skew_is_diagnostic_and_zero_skew_fit_uses_pixel_error(self):
        x, y = np.meshgrid(np.linspace(20,300,15), np.linspace(20,220,15))
        source = np.column_stack([x.ravel(), y.ravel()])
        target_k = self.k.copy()
        target_k[0,0] *= 2
        target_k[1,1] *= 2
        target_k[0,1] = .025 * min(target_k[0,0], target_k[1,1])
        homography = target_k @ np.linalg.inv(self.k)
        target = cv2.perspectiveTransform(source[:,None], homography)[:,0]
        # The old RQ check rejects this even though a useful zero-skew fit exists.
        with self.assertRaises(ValueError):
            lg.decompose_same_center(homography, self.k)
        k, rotation, stats = lg.fit_same_center(source, target, homography, self.k, (480,640))
        self.assertGreater(stats["initial_skew_ratio"], lg.MAX_SKEW_RATIO)
        self.assertEqual(k[0,1], 0)
        self.assertLess(stats["median_error_px"], lg.MAX_MEDIAN_ERROR)
        self.assertLess(stats["p95_error_px"], lg.MAX_P95_ERROR)
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-8)
        # A very poor same-center fit still fails; the fix does not disable validation.
        target_k[0,1] = .8 * min(target_k[0,0], target_k[1,1])
        homography = target_k @ np.linalg.inv(self.k)
        target = cv2.perspectiveTransform(source[:,None], homography)[:,0]
        with self.assertRaises(lg.LensAlignmentError) as caught:
            lg.fit_same_center(source, target, homography, self.k, (480,640))
        self.assertIn("p95_error_px", caught.exception.diagnostics)

    def test_alignment_failure_writes_diagnostics(self):
        import json
        prediction = self.make_prediction()
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for name in ["long.jpg", "mid.jpg", "close.jpg"]:
                path = Path(temp) / name
                Image.new("RGB", (10,8), (100,100,100)).save(path)
                paths.append(str(path))
            failure = lg.LensAlignmentError("fit rejected", {"initial_skew_ratio":.2, "median_error_px":9.})
            with patch.object(lg, "match_lens", side_effect=failure), self.assertRaises(ValueError):
                lg.prepare_long_geometry(prediction, paths, temp)
            diagnostics = json.loads((Path(temp)/"long_geometry_alignment.json").read_text())
            self.assertEqual(diagnostics["status"], "failed")
            self.assertEqual(diagnostics["failed_image"], "close.jpg")
            self.assertEqual(diagnostics["failed_match"]["initial_skew_ratio"], .2)
            self.assertEqual(prediction.extrinsics.shape[0], 1)

    def test_fusion_density_coverage_feather_and_occlusion(self):
        k0 = np.array([[10., 0, 10], [0, 10., 10], [0, 0, 1]])
        ks = np.stack([k0.copy(), k0, k0.copy()])
        ks[0, :2, :2] *= 3  # close, long, mid (sorted order)
        ks[2, :2, :2] *= 2
        images = {name: np.full((21, 21, 3), color, np.uint8)
                  for name, color in [("close.jpg", [0, 0, 255]),
                                      ("long.jpg", [255, 0, 0]), ("mid.jpg", [0, 255, 0])]}
        points = np.array([[0, 0, 2], [0.8, 0, 2], [1.6, 0, 2],
                           [0, 0, -2], [0, 0, 4], [8, 0, 2]])
        colors, covered, counts = lg.fuse_colors(points, images, np.tile(self.e, (3, 1, 1)), ks)
        np.testing.assert_allclose(colors[:3], [[0, 0, 1], [0, 1, 0], [1, 0, 0]])
        np.testing.assert_array_equal(covered, [True, True, True, False, False, False])
        self.assertEqual(counts["long.jpg"], 3)
        # A point near the target border must blend, not abruptly switch.
        points = np.array([[0.64, 0, 2]])
        colors, _, _ = lg.fuse_colors(points, images, np.tile(self.e, (3, 1, 1)), ks)
        self.assertGreater(colors[0, 1], 0)
        self.assertGreater(colors[0, 2], 0)

    def make_prediction(self):
        h, w = 8, 10
        k = np.array([[8., 0, 4.5], [0, 8., 3.5], [0, 0, 1]])
        y, x = np.indices((h, w))
        xyz = np.stack([(x-k[0, 2])/8*4, (y-k[1, 2])/8*4, np.full_like(x, 4)], -1)
        gaussians = SimpleNamespace(
            means=ArrayTensor(xyz.reshape(1, -1, 3)),
            harmonics=ArrayTensor(np.zeros((1, h*w, 3, 4), np.float32)),
            scales=ArrayTensor(np.ones((1, h*w, 3), np.float32)),
            rotations=ArrayTensor(np.tile([1., 0, 0, 0], (1, h*w, 1))),
            opacities=ArrayTensor(np.ones((1, h*w), np.float32)))
        return SimpleNamespace(depth=np.full((1, h, w), 4.), conf=np.arange(h*w).reshape(1,h,w),
                               extrinsics=self.e[None].copy(), intrinsics=k[None],
                               processed_images=np.zeros((1,h,w,3), np.uint8),
                               is_metric=True, scale_factor=2., gaussians=gaussians)

    def test_prepare_preserves_single_geometry_and_fuses_sh_and_point_colors(self):
        prediction = self.make_prediction()
        before = {name: np.asarray(getattr(prediction.gaussians, name)).copy()
                  for name in ["means", "scales", "rotations", "opacities"]}
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for name, value in [("close.jpg", 220), ("long.jpg", 60), ("mid.jpg", 140)]:
                path = Path(temp) / name
                Image.new("RGB", (10, 8), (value, value, value)).save(path)
                paths.append(str(path))
            def mock_match(base, target, k):
                k = k.copy()
                k[:2, :2] *= 2 if target[0,0,0] < 200 else 3
                return k, np.eye(3), dict(matches=100, inliers=95, median_error_px=.1)
            with patch.object(lg, "match_lens", side_effect=mock_match):
                extrinsics, ks, stats = lg.prepare_long_geometry(prediction, paths, temp)
            self.assertEqual(extrinsics.shape, (3, 3, 4))
            self.assertEqual(ks.shape, (3, 3, 3))
            self.assertEqual(prediction.depth.shape, (1, 8, 10))
            self.assertEqual(prediction.intrinsics.shape, (1, 3, 3))
            self.assertTrue((Path(temp) / "long_geometry_alignment.json").exists())
            self.assertEqual(stats["geometry_points"], 80)
        for name, array in before.items():
            np.testing.assert_array_equal(getattr(prediction.gaussians, name), array)
        dc_rgb = prediction.gaussians.harmonics[0, :, :, 0] * lg.SH_C0 + .5
        np.testing.assert_allclose(dc_rgb * 255, prediction.processed_images.reshape(-1,3), atol=1)
        self.assertGreater(prediction.processed_images.max(), 200)

    def test_fused_ply_roundtrip_all_attributes_and_chunk_boundaries(self):
        prediction = self.make_prediction()
        gs = prediction.gaussians
        gs.harmonics[:] = np.arange(gs.harmonics.size).reshape(gs.harmonics.shape) / 1000
        gs.scales[:] = [.01, .02, .03]
        gs.opacities[:] = np.linspace(0, 1, 80)
        snapshots = {name: np.asarray(getattr(gs, name)).copy()
                     for name in ["means", "scales", "rotations", "opacities", "harmonics"]}
        with tempfile.TemporaryDirectory() as temp, patch.object(lg, "CHUNK_SIZE", 7):
            path = Path(temp) / "da3_fused.ply"
            self.assertEqual(lg.save_fused_gaussians(gs, path), str(path))
            header, payload = path.read_bytes().split(b"end_header\n", 1)
            self.assertIn(b"element vertex 80", header)
            self.assertIn(b"format binary_little_endian 1.0", header)
            names = [line.decode().split()[-1] for line in header.splitlines()
                     if line.startswith(b"property float ")]
            vertices = np.frombuffer(payload, dtype=[(name, "<f4") for name in names])
            self.assertEqual(len(vertices), 80)  # No pruning / densification.
            for i, name in enumerate(["x", "y", "z"]):
                np.testing.assert_allclose(vertices[name], gs.means[0,:,i])
                np.testing.assert_allclose(vertices[f"scale_{i}"], np.log(gs.scales[0,:,i]))
                np.testing.assert_allclose(vertices[f"f_dc_{i}"], gs.harmonics[0,:,i,0])
            rest = gs.harmonics[0,:,:,1:].reshape(80, -1)
            for i in range(rest.shape[1]):
                np.testing.assert_allclose(vertices[f"f_rest_{i}"], rest[:,i])
            for i in range(4):
                np.testing.assert_allclose(vertices[f"rot_{i}"], gs.rotations[0,:,i])
            decoded_opacity = 1 / (1 + np.exp(-vertices["opacity"]))
            np.testing.assert_allclose(decoded_opacity, np.clip(gs.opacities[0], 1e-6, 1-1e-6),
                                       atol=1e-7)
        for name, original in snapshots.items():
            np.testing.assert_array_equal(getattr(gs, name), original)

    def test_invalid_gaussian_export_preserves_previous_file(self):
        gs = self.make_prediction().gaussians
        gs.scales[0,20,0] = np.nan
        with tempfile.TemporaryDirectory() as temp, patch.object(lg, "CHUNK_SIZE", 7):
            path = Path(temp) / "da3_fused.ply"
            path.write_bytes(b"previous valid file")
            with self.assertRaises(ValueError):
                lg.save_fused_gaussians(gs, path)
            self.assertEqual(path.read_bytes(), b"previous valid file")
            self.assertFalse(path.with_suffix(".ply.tmp").exists())

    def test_wrapper_only_long_forward_and_three_camera_export(self):
        # Execute actual infer body with model/export spies, without importing DA3 / CUDA.
        tree = ast.parse((ROOT / "DA3/run_da3_full_crop_dev.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "run_DA3")
        infer = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "infer")
        prediction = self.make_prediction()
        calls = {}
        def forward(images, **kwargs):
            calls["forward"] = (images, kwargs)
            return prediction, None  # local API tuple return
        def prepare(pred, images, export):
            calls["prepare"] = images
            extr = np.tile(self.e, (len(images),1,1))
            extr[:,:,3] = [0,0,-2]
            return extr, np.tile(self.k, (len(images),1,1)), {
                "mid.jpg":dict(matches=40, inliers=35, median_error_px=.2),
                "close.jpg":dict(matches=30, inliers=28, median_error_px=.3),
                "geometry_points":80, "colored_points":{}}
        def export(pred, directory, **kwargs):
            calls["export"] = kwargs
            return "render-result"
        def save(*args, **kwargs):
            calls["save"] = kwargs
            calls["save_render_result"] = args[1]
        scope = dict(Path=Path, copy=copy, time=SimpleNamespace(time=lambda:0), logger=SimpleNamespace(info=lambda *_:None),
                     save_sparserecon=save, gc=SimpleNamespace(collect=lambda:None),
                     report_cuda=lambda *_:None,
                     torch=SimpleNamespace(as_tensor=ArrayTensor, cuda=SimpleNamespace(empty_cache=lambda:None)))
        exec(compile(ast.Module(body=[infer], type_ignores=[]), "<infer>", "exec"), scope)
        modules = {}
        for name in ["depth_anything_3", "depth_anything_3.utils",
                     "depth_anything_3.utils.export", "depth_anything_3.utils.export.gs",
                     "depth_anything_3.utils.named_lens_trajectories",
                     "depth_anything_3.utils.fused_preview",
                     "depth_anything_3.utils.lens_densify",
                     "depth_anything_3.utils.long_geometry"]:
            modules[name] = ModuleType(name)
        modules["depth_anything_3.utils.named_lens_trajectories"].validate_lens_names = lambda x:None
        modules["depth_anything_3.utils.long_geometry"].prepare_long_geometry = prepare
        modules["depth_anything_3.utils.long_geometry"].select_lens_images = lg.select_lens_images
        def save_fused(gs, path):
            calls["fused_ply"] = (gs, path)
            return str(path)
        modules["depth_anything_3.utils.long_geometry"].save_fused_gaussians = save_fused
        def preview(before, after, cameras, intrinsics, paths, hw, scale, directory):
            calls["preview"] = (before, after, cameras, intrinsics, paths, hw, scale, directory)
            return dict(gaussian_count_after=80, views={})
        modules["depth_anything_3.utils.fused_preview"].render_fused_previews = preview
        modules["depth_anything_3.utils.fused_preview"].render_long_to_close_video = lambda *a, **k:"zoom.mp4"
        modules["depth_anything_3.utils.lens_densify"].densify_lens_gaussians = (
            lambda pred, *a: (pred.gaussians, {"base_points":80,"output_points":80}))
        modules["depth_anything_3.utils.export.gs"].export_to_gs_video = export
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, modules):
            for name in ["long.jpg", "mid.jpg", "close.jpg"]:
                (Path(temp)/name).touch()
            model = SimpleNamespace(to=lambda **_:None, inference=forward)
            # offload uses positional 'cpu'; allow both.
            model.to = lambda *_, **__:None
            args = SimpleNamespace(colmap_path=temp, data_path=temp, gs_render_path=temp,
                                   extra_view=True, crop_ratio=.8, view_num=81, export_size=(100,80),
                                   render_trajectory=True)
            result = scope["infer"](SimpleNamespace(model=model, device="cpu"), args)
            video_calls = calls.copy()
            calls.clear()
            args.render_trajectory = False
            geometry_result = scope["infer"](SimpleNamespace(model=model, device="cpu"), args)
            self.assertIsNone(geometry_result)
            self.assertNotIn("export", calls)  # no planner / rasterizer / trajectory rendering
            self.assertEqual(calls["fused_ply"][1].name, "da3_fused.ply")
            self.assertIs(calls["fused_ply"][0], prediction.gaussians)
            self.assertEqual(calls["preview"][-1].name, "fused_preview_long_mid")
            self.assertEqual([Path(p).name for p in calls["prepare"]],["long.jpg","mid.jpg"])
            self.assertIsNot(calls["preview"][0], calls["preview"][1])
            self.assertIsNone(calls["save_render_result"])
            self.assertEqual(calls["save"]["input_cameras"][0].shape, (2,3,4))
            calls = video_calls
        self.assertEqual(result, "render-result")
        self.assertEqual([Path(p).name for p in calls["forward"][0]], ["long.jpg"])
        self.assertIsNone(calls["forward"][1]["export_dir"])
        self.assertTrue(calls["forward"][1]["infer_gs"])
        self.assertEqual(calls["export"]["extrinsics"].shape, (1,2,3,4))
        np.testing.assert_allclose(calls["export"]["extrinsics"][0,:,2,3], -1)
        self.assertEqual(calls["save"]["input_cameras"][0].shape, (2,3,4))
        np.testing.assert_allclose(calls["save"]["input_cameras"][0][:,2,3], -2)

    def test_colmap_single_geometry_three_inputs_and_405_planned_cameras(self):
        tree = ast.parse((ROOT / "DA3/run_da3_full_crop_dev.py").read_text())
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {
            "interpolate_intrinsics_sparse_view", "create_pixel_coordinate_grid", "save_sparserecon"}]
        captured = {}
        def build(points, xyf, colors, extrinsics, intrinsics, resolution, names, **kwargs):
            captured.update(points=points, colors=colors, extrinsics=extrinsics, intrinsics=intrinsics,
                            resolution=resolution, names=names)
            return SimpleNamespace(write=lambda _:None)
        scope = dict(np=np, os=os, Image=Image, batch_np_matrix_to_pycolmap_wo_track=build,
                     trimesh=SimpleNamespace(PointCloud=lambda *_, **__:SimpleNamespace(export=lambda _:None)))
        exec(compile(ast.Module(body=functions, type_ignores=[]), "<colmap>", "exec"), scope)
        prediction = self.make_prediction()
        prediction.processed_images[:] = 200
        cameras = np.tile(self.e, (3,1,1))
        cameras[:,:,3] = [0,0,-2]
        ks = np.tile(prediction.intrinsics[0], (3,1,1))
        ks[0,:2,:2] *= 3
        ks[2,:2,:2] *= 2
        index = [[[1,0],[2,80]], [[2,0],[0,80]], [[1,0],[1,80]],
                 [[2,0],[2,80]], [[0,0],[0,80]], 0]
        render = SimpleNamespace(extrinsics=np.tile(self.e, (405,1,1)),
                                 gen_index=(index, [0]*5))
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for name in ["close.jpg", "long.jpg", "mid.jpg"]:
                path = Path(temp)/name
                Image.new("RGB", (10,8)).save(path)
                paths.append(str(path))
            scope["save_sparserecon"](prediction, render, paths, temp, 81, .8,
                                      export_size=(100,80), input_cameras=(cameras, ks))
            video_captured = captured.copy()
            scope["save_sparserecon"](prediction, None, paths, temp, 81, .8,
                                      export_size=(100,80), input_cameras=(cameras, ks))
            self.assertEqual(captured["extrinsics"].shape, (3,3,4))
            self.assertEqual(captured["intrinsics"].shape, (3,3,3))
            self.assertEqual(len(captured["names"]), 3)
            captured = video_captured
        self.assertEqual(captured["extrinsics"].shape, (408,3,4))
        self.assertEqual(captured["intrinsics"].shape, (408,3,3))
        self.assertEqual(captured["names"], ["input_close.jpg", "input_long.jpg", "input_mid.jpg"])
        self.assertLessEqual(len(captured["points"]), 80)  # no duplicated three-view geometry
        np.testing.assert_allclose(captured["colors"], 200/255.)
        np.testing.assert_allclose(captured["extrinsics"][:3,2,3], -1)
        np.testing.assert_allclose(captured["intrinsics"][:3], ks * np.array([10,10,1])[:,None])
        np.testing.assert_array_equal(cameras[:,:,3], np.tile([0,0,-2], (3,1)))  # no mutation


if __name__ == "__main__":
    unittest.main()
