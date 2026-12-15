# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from loguru import logger
import math
from math import isqrt
from typing import Literal, Optional
import torch
from einops import rearrange, repeat
from tqdm import tqdm
import numpy as np
from depth_anything_3.specs import Gaussians
from depth_anything_3.utils.camera_trj_helpers import (
    interpolate_extrinsics,
    interpolate_intrinsics,
    render_dolly_zoom_path,
    render_stabilization_path,
    render_wander_path,
    render_wobble_inter_path,
    render_sparse_view_gen
)
from depth_anything_3.utils.geometry import affine_inverse, as_homogeneous, get_fov
from depth_anything_3.utils.logger import logger

try:
    from gsplat import rasterization
except ImportError:
    logger.warn(
        "Dependency `gsplat` is required for rendering 3DGS. "
        "Install via: pip install git+https://github.com/nerfstudio-project/"
        "gsplat.git@0b4dddf04cb687367602c01196913cde6a743d70"
    )


def render_3dgs(
    extrinsics: torch.Tensor,  # "batch_views 4 4", w2c
    intrinsics: torch.Tensor,  # "batch_views 3 3", normalized
    image_shape: tuple[int, int],
    gaussian: Gaussians,
    background_color: Optional[torch.Tensor] = None,  # "batch_views 3"
    use_sh: bool = True,
    num_view: int = 1,
    color_mode: Literal["RGB+D", "RGB+ED"] = "RGB+D",
    **kwargs,
) -> tuple[
    torch.Tensor,  # "batch_views 3 height width"
    torch.Tensor,  # "batch_views height width"
]:
    # extract gaussian params
    gaussian_means = gaussian.means
    gaussian_scales = gaussian.scales
    gaussian_quats = gaussian.rotations
    gaussian_opacities = gaussian.opacities
    gaussian_sh_coefficients = gaussian.harmonics
    b, _, _ = extrinsics.shape

    # filter the last 10% low opacity gaussians 
    low_opacity_threshold = torch.quantile(gaussian_opacities, 0.1)
    low_opacity_mask = gaussian_opacities >= low_opacity_threshold

    gaussian_means = gaussian_means[low_opacity_mask].unsqueeze(0)
    gaussian_scales = gaussian_scales[low_opacity_mask].unsqueeze(0)
    gaussian_quats = gaussian_quats[low_opacity_mask].unsqueeze(0)
    gaussian_opacities = gaussian_opacities[low_opacity_mask].unsqueeze(0)
    gaussian_sh_coefficients = gaussian_sh_coefficients[low_opacity_mask].unsqueeze(0)

    gaussian_opacities = gaussian_opacities * 5
    gaussian_opacities = torch.where(gaussian_opacities > 1, 1, gaussian_opacities)

    if background_color is None:
        background_color = repeat(torch.tensor([0.0, 0.0, 0.0]), "c -> b c", b=b).to(
            gaussian_sh_coefficients
        )

    if use_sh:
        _, _, _, n = gaussian_sh_coefficients.shape
        degree = isqrt(n) - 1
        shs = rearrange(gaussian_sh_coefficients, "b g xyz n -> b g n xyz").contiguous()
    else:  # use color
        shs = (
            gaussian_sh_coefficients.squeeze(-1).sigmoid().contiguous()
        )  # (b, g, c), normed to (0, 1)

    h, w = image_shape

    # Use calibrated fx/fy directly: an off-center principal point makes
    # focal recovery from the total left-to-right FOV incorrect.
    focal_length_x = intrinsics[..., 0, 0] * w
    focal_length_y = intrinsics[..., 1, 1] * h

    view_matrix = extrinsics.float()

    all_images = []
    all_radii = []
    all_depths = []
    all_alphas = []
    # render view in a batch based, each batch contains one scene
    # assume the Gaussian parameters are originally repeated along the view dim
    batch_scene = b // num_view

    def index_i_gs_attr(full_attr, idx):
        # return rearrange(full_attr, "(b v) ... -> b v ...", v=num_view)[idx, 0]
        return full_attr[idx]

    for i in range(batch_scene):
        K = repeat(
            torch.tensor(
                [
                    [0, 0, w / 2.0],
                    [0, 0, h / 2.0],
                    [0, 0, 1],
                ]
            ),
            "i j -> v i j",
            v=num_view,
        ).to(gaussian_means)
        K[:, 0, 0] = focal_length_x.reshape(batch_scene, num_view)[i]
        K[:, 1, 1] = focal_length_y.reshape(batch_scene, num_view)[i]
        # Cross-lens image registration can produce off-center principal points.
        camera_ks = intrinsics.reshape(batch_scene, num_view, 3, 3)[i]
        K[:, 0, 2] = camera_ks[:, 0, 2] * w
        K[:, 1, 2] = camera_ks[:, 1, 2] * h

        i_means = index_i_gs_attr(gaussian_means, i)  # [N, 3]
        i_scales = index_i_gs_attr(gaussian_scales, i)
        i_quats = index_i_gs_attr(gaussian_quats, i)
        i_opacities = index_i_gs_attr(gaussian_opacities, i)  # [N,]
        i_colors = index_i_gs_attr(shs, i)  # [N, K, 3]
        i_viewmats = rearrange(view_matrix, "(b v) ... -> b v ...", v=num_view)[i]  # [v, 4, 4]
        i_backgrounds = rearrange(background_color, "(b v) ... -> b v ...", v=num_view)[
            i
        ]  # [v, 3]

        render_colors, render_alphas, info = rasterization(
            means=i_means,
            quats=i_quats,  # [N, 4]
            scales=i_scales,  # [N, 3]
            opacities=i_opacities,
            colors=i_colors,
            viewmats=i_viewmats,  # [v, 4, 4]
            Ks=K,  # [v, 3, 3]
            backgrounds=i_backgrounds,
            render_mode=color_mode,
            width=w,
            height=h,
            packed=False,
            sh_degree=degree if use_sh else None,
        )
        depth = render_colors[..., -1].unbind(dim=0)

        image = rearrange(render_colors[..., :3], "v h w c -> v c h w").unbind(dim=0)
        radii = info["radii"].unbind(dim=0)
        try:
            info["means2d"].retain_grad()  # [1, N, 2]
        except Exception:
            pass
        all_images.extend(image)
        all_depths.extend(depth)
        all_radii.extend(radii)
        all_alphas.extend(render_alphas)

    return torch.stack(all_images), torch.stack(all_depths), torch.stack(all_alphas).repeat(1, 1, 1, 3)


def get_left_right_extrinsics(extrinsic_cp, gaussians_means, degree_x):
    """根据输入的相机外参和点云，生成左右旋转 degree_x 度的两个新外参。

    支持 extrinsic_cp 为 NumPy 数组或 PyTorch Tensor。
    """
    is_numpy = isinstance(extrinsic_cp, np.ndarray)

    # 统一转换成 PyTorch Tensor 进行计算
    if is_numpy:
        device = (
            gaussians_means.device
            if isinstance(gaussians_means, torch.Tensor)
            else "cpu"
        )
        extrinsic_tensor = torch.from_numpy(extrinsic_cp).to(
            device=device, dtype=torch.float32
        )
    else:
        extrinsic_tensor = extrinsic_cp
        device = extrinsic_cp.device

    if isinstance(gaussians_means, np.ndarray):
        means_tensor = torch.from_numpy(gaussians_means).to(device=device)
    else:
        means_tensor = gaussians_means

    dtype = extrinsic_tensor.dtype

    # 1. 计算目标中心点
    target_center = means_tensor.squeeze(0).mean(dim=0)  # (3,)

    # 2. 提取当前相机位置 C = -R^T * t
    ext_3x4 = extrinsic_tensor.squeeze(0)  # (3, 4)
    R_curr = ext_3x4[:, :3]
    t_curr = ext_3x4[:, 3:]
    camera_pos = -R_curr.T @ t_curr  # (3, 1)

    # 3. 构造绕 Y 轴旋转矩阵
    def create_rotation_y(angle_deg):
        rad = torch.tensor(angle_deg * torch.pi / 180.0, device=device, dtype=dtype)
        cos_a = torch.cos(rad)
        sin_a = torch.sin(rad)
        return torch.tensor(
            [[cos_a, 0, sin_a], [0, 1, 0], [-sin_a, 0, cos_a]],
            device=device,
            dtype=dtype,
        )

    def rotate_extrinsic(angle):
        R_rot = create_rotation_y(angle)

        # A. 围绕 target_center 旋转相机位置
        cam_pos_centered = camera_pos.squeeze(1) - target_center
        new_cam_pos = (R_rot @ cam_pos_centered) + target_center
        new_cam_pos = new_cam_pos.unsqueeze(1)

        # B. 旋转相机姿态
        new_R = R_curr @ R_rot.T

        # C. 重新计算平移向量
        new_t = -new_R @ new_cam_pos

        # D. 拼接成 (1, 3, 4)
        return torch.cat([new_R, new_t], dim=1).unsqueeze(0)

    extrinsic_left = rotate_extrinsic(degree_x)
    extrinsic_right = rotate_extrinsic(-degree_x)

    # 如果输入是 NumPy，将输出也转换回 NumPy 数组
    if is_numpy:
        extrinsic_left = extrinsic_left.cpu().numpy()
        extrinsic_right = extrinsic_right.cpu().numpy()

    return extrinsic_left, extrinsic_right


def run_renderer_in_chunk_w_trj_mode(
    gaussians: Gaussians,
    extrinsics: torch.Tensor,  # world2cam, "batch view 4 4" | "batch view 3 4"
    intrinsics: torch.Tensor,  # unnormed intrinsics, "batch view 3 3"
    image_shape: tuple[int, int],
    crop_ratio: float = 1,
    view_num: int = 81,
    extra_view: bool = False,
    chunk_size: Optional[int] = 8,
    trj_mode: Literal[
        "original",
        "smooth",
        "interpolate",
        "interpolate_smooth",
        "wander",
        "dolly_zoom",
        "extend",
        "wobble_inter",
        "sparse_view"
    ] = "wander",
    input_shape: Optional[tuple[int, int]] = None,
    enable_tqdm: Optional[bool] = False,
    **kwargs,
) -> tuple[
    torch.Tensor,  # color, "batch view 3 height width"
    torch.Tensor,  # depth, "batch view height width"
]:
    cam2world = affine_inverse(as_homogeneous(extrinsics))

    if input_shape is not None:
        in_h, in_w = input_shape
    else:
        in_h, in_w = image_shape
    intr_normed = intrinsics.clone().detach()
    intr_normed[..., 0, :] /= in_w
    intr_normed[..., 1, :] /= in_h

    def _smooth_trj_fn_batch(raw_c2ws, k_size=50):
        try:
            smooth_c2ws = torch.stack(
                [render_stabilization_path(c2w_i, k_size) for c2w_i in raw_c2ws],
                dim=0,
            )
        except Exception as e:
            print(f"[DEBUG] Path smoothing failed with error: {e}.")
            smooth_c2ws = raw_c2ws
        return smooth_c2ws

    # get rendered trj
    if trj_mode == "original":
        tgt_c2w = cam2world
        tgt_intr = intr_normed
    elif trj_mode == "smooth":
        tgt_c2w = _smooth_trj_fn_batch(cam2world)
        tgt_intr = intr_normed
    elif trj_mode in ["interpolate", "interpolate_smooth", "extend"]:
        inter_len = 8
        total_len = (cam2world.shape[1] - 1) * inter_len
        if total_len > 24 * 18:  # no more than 18s
            inter_len = max(1, 24 * 10 // (cam2world.shape[1] - 1))
        if total_len < 24 * 2:  # no less than 2s
            inter_len = max(1, 24 * 2 // (cam2world.shape[1] - 1))

        if inter_len > 2:
            t = torch.linspace(0, 1, inter_len, dtype=torch.float32, device=cam2world.device)
            t = (torch.cos(torch.pi * (t + 1)) + 1) / 2
            tgt_c2w_b = []
            tgt_intr_b = []
            for b_idx in range(cam2world.shape[0]):
                tgt_c2w = []
                tgt_intr = []
                for cur_idx in range(cam2world.shape[1] - 1):
                    tgt_c2w.append(
                        interpolate_extrinsics(
                            cam2world[b_idx, cur_idx], cam2world[b_idx, cur_idx + 1], t
                        )[(0 if cur_idx == 0 else 1) :]
                    )
                    tgt_intr.append(
                        interpolate_intrinsics(
                            intr_normed[b_idx, cur_idx], intr_normed[b_idx, cur_idx + 1], t
                        )[(0 if cur_idx == 0 else 1) :]
                    )
                tgt_c2w_b.append(torch.cat(tgt_c2w))
                tgt_intr_b.append(torch.cat(tgt_intr))
            tgt_c2w = torch.stack(tgt_c2w_b)  # b v 4 4
            tgt_intr = torch.stack(tgt_intr_b)  # b v 3 3
        else:
            tgt_c2w = cam2world
            tgt_intr = intr_normed
        if trj_mode in ["interpolate_smooth", "extend"]:
            tgt_c2w = _smooth_trj_fn_batch(tgt_c2w)
        if trj_mode == "extend":
            # apply dolly_zoom and wander in the middle frame
            assert cam2world.shape[0] == 1, "extend only supports for batch_size=1 currently."
            mid_idx = tgt_c2w.shape[1] // 2
            c2w_wd, intr_wd = render_wander_path(
                tgt_c2w[0, mid_idx],
                tgt_intr[0, mid_idx],
                h=in_h,
                w=in_w,
                num_frames=max(36, min(60, mid_idx // 2)),
                max_disp=24.0,
            )
            c2w_dz, intr_dz = render_dolly_zoom_path(
                tgt_c2w[0, mid_idx],
                tgt_intr[0, mid_idx],
                h=in_h,
                w=in_w,
                num_frames=max(36, min(60, mid_idx // 2)),
            )
            tgt_c2w = torch.cat(
                [
                    tgt_c2w[:, :mid_idx],
                    c2w_wd.unsqueeze(0),
                    c2w_dz.unsqueeze(0),
                    tgt_c2w[:, mid_idx:],
                ],
                dim=1,
            )
            tgt_intr = torch.cat(
                [
                    tgt_intr[:, :mid_idx],
                    intr_wd.unsqueeze(0),
                    intr_dz.unsqueeze(0),
                    tgt_intr[:, mid_idx:],
                ],
                dim=1,
            )
    elif trj_mode in ["wander", "dolly_zoom"]:
        if trj_mode == "wander":
            render_fn = render_wander_path
            extra_kwargs = {"max_disp": 24.0}
        else:
            render_fn = render_dolly_zoom_path
            extra_kwargs = {"D_focus": 30.0, "max_disp": 2.0}
        tgt_c2w = []
        tgt_intr = []
        for b_idx in range(cam2world.shape[0]):
            c2w_i, intr_i = render_fn(
                cam2world[b_idx, 0], intr_normed[b_idx, 0], h=in_h, w=in_w, **extra_kwargs
            )
            tgt_c2w.append(c2w_i)
            tgt_intr.append(intr_i)
        tgt_c2w = torch.stack(tgt_c2w)
        tgt_intr = torch.stack(tgt_intr)
    elif trj_mode == "wobble_inter":
        tgt_c2w, tgt_intr = render_wobble_inter_path(
            cam2world=cam2world,
            intr_normed=intr_normed,
            inter_len=10,
            n_skip=3,
        )
    elif trj_mode == "sparse_view":
        extrinsic_cp = cam2world.squeeze(0).inverse().detach().cpu().numpy()[:, :3]
        intrinsics = intr_normed.squeeze(0).detach().cpu().numpy()
    
        if len(extrinsic_cp) == 1:
            degree_x = 10
            extrinsic_left, extrinsic_right = get_left_right_extrinsics_v2(
                extrinsic_cp, gaussians.means, degree_x
            )
            extrinsic_cp = np.concatenate((extrinsic_cp, extrinsic_left, extrinsic_right), 0)
            intrinsics = np.repeat(intrinsics, 3, axis=0)

        # Small world-space sample supplies scale for the local lens wobbles.
        means = gaussians.means.reshape(-1, 3)
        stride = max(1, (len(means) + 4095) // 4096)
        scene_points = means[::stride][:4096].detach().float().cpu().numpy()
        tgt_extrinsic, tgt_intr, gen_index = render_sparse_view_gen(
            extrinsic_cp=extrinsic_cp, intrinsic_cp=intrinsics, crop_ratio=crop_ratio,
            view_num=view_num, extra_view=extra_view, scene_points=scene_points,
        )

        tgt_c2w = affine_inverse(as_homogeneous(tgt_extrinsic))

        tgt_c2w = tgt_c2w.to(cam2world.device)
        tgt_intr = tgt_intr.to(cam2world.device)
    else:
        raise Exception(f"trj mode [{trj_mode}] is not implemented.")

    if trj_mode == "sparse_view":
        render_infos = {}
        render_infos["extrinsics_render"] = tgt_extrinsic
        render_infos["intrinsics_render"] = tgt_intr

    _, v = tgt_c2w.shape[:2]
    tgt_extr = affine_inverse(tgt_c2w)
    if chunk_size is None:
        chunk_size = v
    chunk_size = min(v, chunk_size)
    all_colors = []
    all_depths = []
    all_alphas = []

    for chunk_idx in tqdm(
        range(math.ceil(v / chunk_size)),
        desc="Rendering novel views",
        disable=(not enable_tqdm),
        leave=False,
    ):
        s = int(chunk_idx * chunk_size)
        e = int((chunk_idx + 1) * chunk_size)
        cur_n_view = tgt_extr[:, s:e].shape[1]
        color, depth, alphas = render_3dgs(
            extrinsics=rearrange(tgt_extr[:, s:e], "b v ... -> (b v) ..."),  # w2c
            intrinsics=rearrange(tgt_intr[:, s:e], "b v ... -> (b v) ..."),  # normed
            image_shape=image_shape,
            gaussian=gaussians,
            num_view=cur_n_view,
            **kwargs,
        )
        color_cpu = color.cpu()
        depth_cpu = depth.cpu()
        alphas_cpu = alphas.cpu()
        del color, depth, alphas
        all_colors.append(rearrange(color_cpu, "(b v) ... -> b v ...", v=cur_n_view))
        all_depths.append(rearrange(depth_cpu, "(b v) ... -> b v ...", v=cur_n_view))
        all_alphas.append(rearrange(alphas_cpu, "(b v) ... -> b v ...", v=cur_n_view))
    all_colors = torch.cat(all_colors, dim=1)
    all_depths = torch.cat(all_depths, dim=1)
    all_alphas = torch.cat(all_alphas, dim=1)

    filter_mask = all_alphas[..., 0] < 0.999
    depth_threshold = torch.quantile(all_depths.view(all_depths.shape[0], all_depths.shape[1], -1), 0.7, dim=-1).unsqueeze(-1).unsqueeze(-1).repeat(1, 1, all_depths.shape[-2], all_depths.shape[-1])
    depth_mask = all_depths > depth_threshold
    filter_mask = filter_mask & depth_mask

    # filter as 0 or 1
    all_alphas[filter_mask] = 0
    all_alphas[~filter_mask] = 1

    kernel_size = 7
    padding = kernel_size // 2
    
    # 定义 min_pool2d（通过负数转换）
    all_alphas = all_alphas.squeeze().permute(0, 3, 1, 2)
    def min_pool2d(x):
        return -torch.nn.functional.max_pool2d(-x, kernel_size, stride=1, padding=padding)

    all_alphas = all_alphas.permute(0, 2, 3, 1) > 0.5 
    all_alphas = all_alphas.to(torch.uint8).unsqueeze(0)

    if trj_mode == "sparse_view":
        return all_colors, all_depths, gen_index, render_infos, all_alphas

    return all_colors, all_depths, all_alphas


def get_robust_target_center(
    extrinsic_cp, gaussians_means, strategy="nearest_percentile"
):
    """根据相机位置和深度分布，稳健地计算目标关注焦点 (target_center)。

    Strategy 可选:
    - 'nearest_percentile': 取距离最近的前 10%~30% 点云的几何中心（推荐，最抗背景干扰）
    - 'median_depth': 取深度中位数的点云中心（适合目标占据屏幕主要位置）
    - 'absolute_nearest': 绝对最近点（简单直接，但容易受离群噪声影响）
    """
    # 统一转换类型
    if isinstance(extrinsic_cp, np.ndarray):
        ext_tensor = torch.from_numpy(extrinsic_cp).to(
            device=gaussians_means.device, dtype=torch.float32
        )
    else:
        ext_tensor = extrinsic_cp

    ext_3x4 = ext_tensor.squeeze(0)
    R_curr = ext_3x4[:, :3]
    t_curr = ext_3x4[:, 3:]

    # 1. 计算相机在世界坐标系下的绝对位置 C = -R^T * t
    camera_pos = (-R_curr.T @ t_curr).squeeze(1)  # (3,)

    # 2. 计算所有点到相机位置的欧氏距离 (1, N, 3) -> (N,)
    pts = gaussians_means.squeeze(0)  # (N, 3)
    distances = torch.norm(pts - camera_pos, dim=1)  # (N,)

    # 策略 1：取距离最近的前 20% 点云的中心（推荐）
    if strategy == "nearest_percentile":
        # 排除绝对最近的 1% 异常噪点，取 1% 到 20% 之间的点
        k_min = int(len(distances) * 0.01)
        k_max = int(len(distances) * 0.20)

        # 排序获取索引
        sorted_indices = torch.argsort(distances)
        valid_indices = sorted_indices[k_min:k_max]

        target_center = pts[valid_indices].mean(dim=0)

    # 策略 2：基于中位数深度的点
    elif strategy == "median_depth":
        median_dist = torch.median(distances)
        # 取距离中位数 ± 10% 范围内的点
        mask = torch.abs(distances - median_dist) < (median_dist * 0.1)
        target_center = pts[mask].mean(dim=0)

    # 策略 3：绝对最近的点
    elif strategy == "absolute_nearest":
        min_idx = torch.argmin(distances)
        target_center = pts[min_idx]

    return target_center

def get_left_right_extrinsics_v2(
    extrinsic_cp, gaussians_means, degree_x, strategy="nearest_percentile"
):
    is_numpy = isinstance(extrinsic_cp, np.ndarray)

    if is_numpy:
        device = (
            gaussians_means.device
            if isinstance(gaussians_means, torch.Tensor)
            else "cpu"
        )
        extrinsic_tensor = torch.from_numpy(extrinsic_cp).to(
            device=device, dtype=torch.float32
        )
    else:
        extrinsic_tensor = extrinsic_cp
        device = extrinsic_cp.device

    means_tensor = (
        torch.from_numpy(gaussians_means).to(device=device)
        if isinstance(gaussians_means, np.ndarray)
        else gaussians_means
    )
    dtype = extrinsic_tensor.dtype

    # 【关键修改】：使用上面更稳健的选点逻辑
    target_center = get_robust_target_center(
        extrinsic_tensor, means_tensor, strategy=strategy
    )

    # 以下外参变换逻辑不变...
    ext_3x4 = extrinsic_tensor.squeeze(0)
    R_curr, t_curr = ext_3x4[:, :3], ext_3x4[:, 3:]
    camera_pos = -R_curr.T @ t_curr

    def create_rotation_y(angle_deg):
        rad = torch.tensor(angle_deg * torch.pi / 180.0, device=device, dtype=dtype)
        cos_a, sin_a = torch.cos(rad), torch.sin(rad)
        return torch.tensor(
            [[cos_a, 0, sin_a], [0, 1, 0], [-sin_a, 0, cos_a]],
            device=device,
            dtype=dtype,
        )

    def rotate_extrinsic(angle):
        R_rot = create_rotation_y(angle)
        cam_pos_centered = camera_pos.squeeze(1) - target_center
        new_cam_pos = (R_rot @ cam_pos_centered) + target_center
        new_cam_pos = new_cam_pos.unsqueeze(1)

        new_R = R_curr @ R_rot.T
        new_t = -new_R @ new_cam_pos
        return torch.cat([new_R, new_t], dim=1).unsqueeze(0)

    extrinsic_left = rotate_extrinsic(degree_x)
    extrinsic_right = rotate_extrinsic(-degree_x)

    if is_numpy:
        extrinsic_left = extrinsic_left.cpu().numpy()
        extrinsic_right = extrinsic_right.cpu().numpy()

    return extrinsic_left, extrinsic_right

