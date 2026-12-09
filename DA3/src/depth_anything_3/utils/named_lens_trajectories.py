"""Five named trajectories for long.jpg, mid.jpg and close.jpg inputs.

Operate directly on camera poses: no shared look-at center or yaw sorting is
needed when the three lenses have almost coincident optical centers.
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


INPUT_NAMES = ("close.jpg", "long.jpg", "mid.jpg")  # DA3's existing sorted order.
WOBBLE_YAW_DEG = 3.0
WOBBLE_PITCH_DEG = 2.0


def validate_lens_names(image_names):
    names = [Path(name).name for name in image_names]
    if len(names) != 3 or set(names) != set(INPUT_NAMES):
        raise ValueError("This trajectory branch requires exactly long.jpg, mid.jpg and close.jpg")
    return names


def _camera_center(extrinsic):
    return -extrinsic[:, :3].T @ extrinsic[:, 3]


def _transition(start, end, count):
    times = np.linspace(0.0, 1.0, count)
    c2w_rotations = np.stack([start[:, :3].T, end[:, :3].T])
    rotations = Slerp([0.0, 1.0], Rotation.from_matrix(c2w_rotations))(times).as_matrix()
    centers = ((1.0 - times[:, None]) * _camera_center(start)
               + times[:, None] * _camera_center(end))
    w2c = rotations.transpose(0, 2, 1)
    poses = np.concatenate([w2c, -np.einsum("nij,nj->ni", w2c, centers)[..., None]], axis=2)
    poses[0], poses[-1] = start, end
    return poses


def _focus_distance(extrinsic, intrinsic, points):
    camera_points = points @ extrinsic[:, :3].T + extrinsic[:, 3]
    forward = camera_points[:, 2] > 1e-6
    if not forward.any():
        raise ValueError("No Gaussian points in front of a lens camera; cannot scale its local wobble")
    camera_points = camera_points[forward]
    projected = camera_points @ intrinsic.T
    uv = projected[:, :2] / projected[:, 2:3]
    # Intrinsics here are normalized to image dimensions by the DA3 renderer.
    for lo, hi in ((0.25, 0.75), (0.0, 1.0)):
        visible = ((uv >= lo) & (uv <= hi)).all(axis=1)
        if visible.any():
            return float(np.median(camera_points[visible, 2]))
    return float(np.median(camera_points[:, 2]))


def _closed_wobble(extrinsic, intrinsic, points, count):
    distance = _focus_distance(extrinsic, intrinsic, points)
    c2w_rotation = extrinsic[:, :3].T
    origin = _camera_center(extrinsic)
    focus = origin + distance * c2w_rotation[:, 2]
    # Cap apparent motion for narrow-FOV telephoto images as well as in degrees.
    ax = min(np.deg2rad(WOBBLE_YAW_DEG), np.arctan(0.06 / intrinsic[0, 0]))
    ay = min(np.deg2rad(WOBBLE_PITCH_DEG), np.arctan(0.04 / intrinsic[1, 1]))
    times = np.linspace(0.0, 1.0, count)
    envelope = np.sin(np.pi * times) ** 2
    dx = distance * np.tan(ax) * np.sin(2 * np.pi * times) * envelope
    dy = distance * np.tan(ay) * np.sin(4 * np.pi * times) * envelope
    # Stay on the sphere about this camera's focus, rather than translating
    # about an unreliable global scene center. The camera always faces focus.
    dz = distance - np.sqrt(np.maximum(distance ** 2 - dx ** 2 - dy ** 2, 0.0))
    centers = origin + np.stack([dx, dy, dz], axis=1) @ c2w_rotation.T
    z = focus - centers
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    x = np.cross(np.broadcast_to(c2w_rotation[:, 1], z.shape), z)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)
    w2c = np.stack([x, y, z], axis=1)
    poses = np.concatenate([w2c, -np.einsum("nij,nj->ni", w2c, centers)[..., None]], axis=2)
    poses[0], poses[-1] = extrinsic, extrinsic
    return poses


def plan_three_lens_trajectories(extrinsics, intrinsics, view_num, scene_points,
                                image_names=INPUT_NAMES):
    """Return [5*F,3,4], [5*F,3,3], and the existing (gen_index, enhance) plan."""
    names = validate_lens_names(image_names)
    if not isinstance(view_num, (int, np.integer)) or view_num < 5 or (view_num - 1) % 4:
        raise ValueError("view_num must be 4n+1 and at least 5 (normally 81)")
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if extrinsics.shape not in ((3, 3, 4), (3, 4, 4)) or intrinsics.shape != (3, 3, 3):
        raise ValueError("Expected exactly three camera poses and three intrinsic matrices")
    extrinsics = extrinsics[:, :3, :4]
    if (not np.isfinite(extrinsics).all() or not np.isfinite(intrinsics).all()
            or (intrinsics[:, (0, 1), (0, 1)] <= 0).any()):
        raise ValueError("Lens poses / intrinsics must be finite, with positive focal lengths")
    points = np.asarray(scene_points, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError("Valid Gaussian points are required to scale the lens wobbles")
    lookup = {name: i for i, name in enumerate(names)}
    pairs = [("long.jpg", "mid.jpg"), ("mid.jpg", "close.jpg"),
             ("long.jpg", "long.jpg"), ("mid.jpg", "mid.jpg"),
             ("close.jpg", "close.jpg")]
    poses, cameras, indexes = [], [], []
    times = np.linspace(0.0, 1.0, view_num)[:, None, None]
    for start_name, end_name in pairs:
        start, end = lookup[start_name], lookup[end_name]
        if start == end:
            clip = _closed_wobble(extrinsics[start], intrinsics[start], points, view_num)
        else:
            clip = _transition(extrinsics[start], extrinsics[end], view_num)
        poses.append(clip)
        # Keep the exact linear K schedule used by save_sparserecon's exporter.
        cameras.append((1.0 - times) * intrinsics[start] + times * intrinsics[end])
        indexes.append([[start, 0], [end, view_num - 1]])
    # No additional upper/lower/crop trajectories, and no full-circle scene flag.
    return (np.concatenate(poses).astype(np.float32),
            np.concatenate(cameras).astype(np.float32), (indexes + [0], [0] * 5))
