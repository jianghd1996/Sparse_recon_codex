"""CPU tests: python -m unittest discover -s tests -p test_named_lens_trajectories.py"""
import ast
import importlib.util
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "lens_planner", ROOT / "DA3/src/depth_anything_3/utils/named_lens_trajectories.py"
)
planner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(planner)


class LensTrajectoryTest(unittest.TestCase):
    def setUp(self):
        self.poses = np.tile(np.eye(4)[:3], (3, 1, 1))
        self.intrinsics = np.tile(np.eye(3), (3, 1, 1))
        self.intrinsics[:, 0, 0] = [3, 0.8, 1.5]
        self.intrinsics[:, 1, 1] = [3, 0.8, 1.5]
        self.intrinsics[:, :2, 2] = 0.5
        rng = np.random.default_rng(43)
        self.points = rng.uniform([-1, -1, 4], [1, 1, 6], (4096, 3))

    def plan(self, **kwargs):
        args = dict(extrinsics=self.poses, intrinsics=self.intrinsics,
                    view_num=81, scene_points=self.points)
        args.update(kwargs)
        return planner.plan_three_lens_trajectories(**args)

    def test_five_paths_indices_and_colmap_intrinsics(self):
        poses, ks, (index, enhance) = self.plan()
        self.assertEqual(poses.shape, (405, 3, 4))
        self.assertEqual(ks.shape, (405, 3, 3))
        self.assertEqual(index, [[[1, 0], [2, 80]], [[2, 0], [0, 80]],
                                 [[1, 0], [1, 80]], [[2, 0], [2, 80]],
                                 [[0, 0], [0, 80]], 0])
        self.assertEqual(enhance, [0] * 5)
        # Execute the unchanged exporter's actual function without importing GPU modules.
        tree = ast.parse((ROOT / "DA3/run_da3_full_crop_dev.py").read_text())
        func = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "interpolate_intrinsics_sparse_view")
        scope = {"np": np}
        exec(compile(ast.Module(body=[func], type_ignores=[]), "<exporter>", "exec"), scope)
        expected = scope["interpolate_intrinsics_sparse_view"](self.intrinsics, index[:-1], 81)
        np.testing.assert_allclose(ks, expected, rtol=1e-6)

    def test_coincident_lenses_zoom_and_closed_spherical_wobbles(self):
        poses, ks, _ = self.plan()
        np.testing.assert_allclose(poses[:162], np.tile(self.poses[0], (162, 1, 1)))
        self.assertGreater(abs(ks[80, 0, 0] - ks[0, 0, 0]), 0.5)
        for segment, anchor in [(2, 1), (3, 2), (4, 0)]:
            clip = poses[segment * 81:(segment + 1) * 81]
            np.testing.assert_array_equal(clip[0], self.poses[anchor])
            np.testing.assert_array_equal(clip[-1], self.poses[anchor])
            rotations = clip[:, :, :3]
            centers = -np.einsum("nji,nj->ni", rotations, clip[:, :, 3])
            distance = planner._focus_distance(self.poses[anchor], self.intrinsics[anchor], self.points)
            focus = np.array([0, 0, distance])
            np.testing.assert_allclose(np.linalg.norm(centers - focus, axis=1), distance, rtol=1e-6)
            toward = focus - centers
            toward /= np.linalg.norm(toward, axis=1, keepdims=True)
            np.testing.assert_allclose(rotations[:, 2, :], toward, atol=1e-6)
            np.testing.assert_allclose(rotations @ rotations.transpose(0, 2, 1),
                                       np.tile(np.eye(3), (81, 1, 1)), atol=1e-6)
            np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-6)
            self.assertGreater(np.linalg.norm(centers, axis=1).max(), 0.01)
            self.assertLess(np.linalg.norm(centers[1] - centers[0]),
                            np.linalg.norm(centers[30] - centers[29]))
            np.testing.assert_allclose(ks[segment * 81:(segment + 1) * 81],
                                       np.tile(self.intrinsics[anchor], (81, 1, 1)), rtol=1e-6)

    def test_different_poses_and_filename_order(self):
        self.poses[:, :, :3] = Rotation.from_euler("y", np.array([[4], [-3], [2]]), degrees=True).as_matrix()
        self.poses[:, :, 3] = [[-0.2, 0.1, 0], [0.3, 0, 0.1], [0, -0.2, 0]]
        original = self.poses.copy()
        poses, ks, _ = self.plan()
        for segment, (a, b) in enumerate([(1, 2), (2, 0), (1, 1), (2, 2), (0, 0)]):
            np.testing.assert_array_equal(poses[segment * 81], self.poses[a].astype(np.float32))
            np.testing.assert_array_equal(poses[(segment + 1) * 81 - 1], self.poses[b].astype(np.float32))
        order = [1, 2, 0]
        shuffled, shuffled_ks, _ = self.plan(
            extrinsics=self.poses[order], intrinsics=self.intrinsics[order],
            image_names=[planner.INPUT_NAMES[i] for i in order])
        np.testing.assert_allclose(shuffled, poses)
        np.testing.assert_allclose(shuffled_ks, ks)
        np.testing.assert_array_equal(self.poses, original)

    def test_scene_scale_invariance(self):
        self.poses[:, :, 3] = [[0.1, 0, 0], [0, 0.2, 0], [0, 0, -0.1]]
        poses, _, _ = self.plan()
        scaled_inputs = self.poses.copy()
        scaled_inputs[:, :, 3] *= 7
        scaled, _, _ = self.plan(extrinsics=scaled_inputs, scene_points=self.points * 7)
        np.testing.assert_allclose(scaled[:, :, :3], poses[:, :, :3], atol=1e-6)
        np.testing.assert_allclose(scaled[:, :, 3], poses[:, :, 3] * 7, atol=1e-6)

    def test_invalid_inputs(self):
        for kwargs in [dict(view_num=80), dict(view_num=1),
                       dict(image_names=["a.jpg", "mid.jpg", "close.jpg"]),
                       dict(scene_points=[]), dict(scene_points=-self.points)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.plan(**kwargs)


if __name__ == "__main__":
    unittest.main()
