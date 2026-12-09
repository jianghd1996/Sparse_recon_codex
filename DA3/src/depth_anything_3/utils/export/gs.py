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

import os
import copy
from typing import Literal, Optional
import moviepy.editor as mpy
import torch, random
import numpy as np
from einops import rearrange, repeat

from depth_anything_3.model.utils.gs_renderer import run_renderer_in_chunk_w_trj_mode
from depth_anything_3.specs import Prediction
from depth_anything_3.utils.gsply_helpers import save_gaussian_ply
from depth_anything_3.utils.export.glb import export_to_glb
from depth_anything_3.utils.layout_helpers import hcat, vcat
from depth_anything_3.utils.visualize import vis_depth_map_tensor
from depth_anything_3.specs import Gaussians, RenderResult

import torch.nn as nn
# from fused_ssim import fused_ssim

VIDEO_QUALITY_MAP = {
    "low": {"crf": "28", "preset": "veryfast"},
    "medium": {"crf": "23", "preset": "medium"},
    "high": {"crf": "18", "preset": "slow"},
}


def export_to_gs_ply(
    prediction: Prediction,
    export_dir: str,
    gs_views_interval: Optional[
        int
    ] = 1,  # export GS every N views, useful for extremely dense inputs
):
    gs_world = prediction.gaussians
    pred_depth = torch.from_numpy(prediction.depth).unsqueeze(-1).to(gs_world.means)  # v h w 1
    pred_conf = torch.from_numpy(prediction.conf).unsqueeze(-1).to(gs_world.means)
    # os.makedirs(os.path.join(export_dir, "gs_ply"), exist_ok=True)
    ply_path = os.path.dirname(export_dir)
    save_path = os.path.join(ply_path, f"3dgs.ply")
    if gs_views_interval is None:  # select around 12 views in total
        gs_views_interval = max(pred_depth.shape[0] // 12, 1)

    save_gaussian_ply(
        gaussians=gs_world,
        save_path=save_path,
        ctx_depth=pred_depth,
        shift_and_scale=False,
        save_sh_dc_only=True,
        gs_views_interval=gs_views_interval,
        inv_opacity=True,
        prune_by_depth_percent=0.99,
        prune_border_gs=True,
        match_3dgs_mcmc_dev=False,
        pred_conf=pred_conf
    )


def export_to_gs_video(
    prediction: Prediction,
    export_dir: str,
    crop_ratio: float,
    view_num: int,
    extra_view: bool,
    extrinsics: Optional[torch.Tensor] = None,  # render views' world2cam, "b v 4 4"
    intrinsics: Optional[torch.Tensor] = None,  # render views' unnormed intrinsics, "b v 3 3"
    out_image_hw: Optional[tuple[int, int]] = None,  # render views' resolution, (h, w)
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
    ] = "extend",
    color_mode: Literal["RGB+D", "RGB+ED"] = "RGB+ED",
    vis_depth: Optional[Literal["hcat", "vcat"]] = "hcat",
    enable_tqdm: Optional[bool] = True,
    output_name: Optional[str] = None,
    video_quality: Literal["low", "medium", "high"] = "high",
) -> None:
    gs_world = copy.deepcopy(prediction.gaussians)
    # if target poses are not provided, render the (smooth/interpolate) input poses
    if extrinsics is not None:
        tgt_extrs = extrinsics
    else:
        tgt_extrs = torch.from_numpy(prediction.extrinsics).unsqueeze(0).to(gs_world.means)
        if prediction.is_metric:
            scale_factor = prediction.scale_factor
            if scale_factor is not None:
                tgt_extrs[:, :, :3, 3] /= scale_factor
    tgt_intrs = (
        intrinsics
        if intrinsics is not None
        else torch.from_numpy(prediction.intrinsics).unsqueeze(0).to(gs_world.means)
    )
    # if render resolution is not provided, render the input ones
    if out_image_hw is not None:
        H, W = out_image_hw
    else:
        H, W = prediction.depth.shape[-2:]
        # H *= 2
        # W *= 2

    # if single views, render wander trj
    if tgt_extrs.shape[1] <= 10:
        trj_mode = "sparse_view"
    else:
        trj_mode = "original"

    # align the intrinsic with the render resolution
    pred_h, pred_w = prediction.depth.shape[-2:]
    scale_w = W / pred_w
    scale_h = H / pred_h
    tgt_intrs[:, :, 0, :] *= scale_w
    tgt_intrs[:, :, 1, :] *= scale_h


    src_v, out_h, out_w = prediction.depth.shape

    def trim_select_reshape(element, gs_views):
        selected_element = rearrange(
            element[0], "(v h w) ... -> v h w ...", v=src_v, h=out_h, w=out_w
        )
        selected_element = selected_element[gs_views]
        return rearrange(selected_element, "v h w ... -> 1 (v h w) ...")

    if trj_mode == "original":
        world_means = gs_world.means
        world_shs = gs_world.harmonics
        world_rotations = gs_world.rotations
        gs_scales = gs_world.scales
        gs_opacities = gs_world.opacities

        gs_views = np.array([src_v // 4, src_v // 2, src_v // 4 * 3])
        # if src_v < 90:
        #     gs_views = np.array([0, src_v-1])
        # else:
        #     gs_views = np.array([0, src_v // 2, src_v-1])
        print(f"too many frame, keep {gs_views} views")

        # gs_views = np.array([np.random.randint(src_v)])
        # select_num = np.random.randint(1, min(6, len(frame_idx)))
        # ref_frames = random.sample(frame_idx, select_num)
        # ref_frames += [0, src_v-1]
        # gs_views = np.array(ref_frames)
        # print(gs_views)

        # print("previous: ", world_means.shape)
        # print("previous: ", world_shs.shape)
        # print("previous: ", world_rotations.shape)
        # print("previous: ", gs_scales.shape)
        # print("previous: ", gs_opacities.shape)
        world_means = trim_select_reshape(world_means, gs_views)
        world_shs = trim_select_reshape(world_shs, gs_views)
        world_rotations = trim_select_reshape(world_rotations, gs_views)
        gs_scales = trim_select_reshape(gs_scales, gs_views)
        gs_opacities = trim_select_reshape(gs_opacities, gs_views)

        gs_world.means = world_means
        gs_world.harmonics = world_shs
        gs_world.rotations = world_rotations
        gs_world.scales = gs_scales
        gs_world.opacities = gs_opacities

    if trj_mode == "sparse_view":
        color, depth, gen_index, render_infos, alphas = run_renderer_in_chunk_w_trj_mode(
            gaussians=gs_world,
            extrinsics=tgt_extrs,
            intrinsics=tgt_intrs,
            image_shape=(H, W),
            chunk_size=chunk_size,
            trj_mode=trj_mode,
            use_sh=True,
            color_mode=color_mode,
            enable_tqdm=enable_tqdm,
            pred_depths=prediction.depth,
            crop_ratio = crop_ratio,
            view_num=view_num,
            extra_view=extra_view,
        )
    else:
        color, depth, alphas = run_renderer_in_chunk_w_trj_mode(
            gaussians=gs_world,
            extrinsics=tgt_extrs,
            intrinsics=tgt_intrs,
            image_shape=(H, W),
            chunk_size=chunk_size,
            trj_mode=trj_mode,
            use_sh=True,
            color_mode=color_mode,
            enable_tqdm=enable_tqdm,
        )

    if trj_mode == "sparse_view":
        intrinsics_render = render_infos['intrinsics_render'][0].cpu().numpy()
        extrinsics_render = render_infos['extrinsics_render'][0].cpu().numpy()
        frames = (color[0].clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
        result = RenderResult(
            gen_index=gen_index,
            intrinsics=intrinsics_render,
            extrinsics=extrinsics_render,
            rendered_images=frames,
        )
        # Alpha/depth filtering is computed during the same Gaussian rasterization.
        # Single-channel uint8 keeps the RGB/mask order and avoids float RGB masks.
        result.rendered_masks = (alphas[0, ..., 0].cpu().numpy() * 255).astype(np.uint8)
        if result.rendered_masks.shape != frames.shape[:3]:
            raise ValueError("Rendered RGB and coverage masks are not aligned")
        return result

    # save as video
    ffmpeg_params = [
        "-crf",
        VIDEO_QUALITY_MAP[video_quality]["crf"],
        "-preset",
        VIDEO_QUALITY_MAP[video_quality]["preset"],
        "-pix_fmt",
        "yuv420p",
    ]  # best compatibility

    # os.makedirs(os.path.join(export_dir, "gs_video"), exist_ok=True)
    
    vis_depth = None
    for idx in range(color.shape[0]):
        video_i = color[idx]
        if vis_depth is not None:
            depth_i = vis_depth_map_tensor(depth[0])
            cat_fn = hcat if vis_depth == "hcat" else vcat
            video_i = torch.stack([cat_fn(c, d) for c, d in zip(video_i, depth_i)])
        frames = list(
            (video_i.clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
        )  # T x H x W x C, uint8, numpy()

        mask_i = alphas[idx].expand(-1, -1, -1, 3)
        frames_mask = list(
            (mask_i.clamp(0, 1) * 255).byte().cpu().numpy()
        )  # T x H x W x C, uint8, numpy()

        fps = 24
        clip = mpy.ImageSequenceClip(frames, fps=fps)
        # output_name = f"{idx:04d}_{trj_mode}" if output_name is None else output_name
        # save_path = os.path.join(export_dir, f"gs_video/{output_name}.mp4")
        # if not os.path.exists(os.path.join(export_dir, "gs_video")):
        #     os.mkdir(os.path.join(export_dir, "gs_video"))
        save_path = export_dir
        # clip.write_videofile(save_path, codec="libx264", audio=False, bitrate="4000k")
        clip.write_videofile(
            save_path,
            codec="libx264",
            audio=False,
            fps=fps,
            ffmpeg_params=ffmpeg_params,
        )

        # fps = 24
        # clip_mask = mpy.ImageSequenceClip(frames_mask, fps=fps)
        # save_mask_path = save_path.replace("gs_render.mp4", "gs_mask_render.mp4")
        # # clip.write_videofile(save_path, codec="libx264", audio=False, bitrate="4000k")
        # clip_mask.write_videofile(
        #     save_mask_path,
        #     codec="libx264",
        #     audio=False,
        #     fps=fps,
        #     ffmpeg_params=ffmpeg_params,
        # )

    return 0, None


def gs_render_train_imgs(
    prediction: Prediction,
    extrinsics: Optional[torch.Tensor] = None,  # render views' world2cam, "b v 4 4"
    intrinsics: Optional[torch.Tensor] = None,  # render views' unnormed intrinsics, "b v 3 3"
    out_image_hw: Optional[tuple[int, int]] = None,  # render views' resolution, (h, w)
    chunk_size: Optional[int] = 4,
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
    ] = "original",
    color_mode: Literal["RGB+D", "RGB+ED"] = "RGB+ED",
    vis_depth: Optional[Literal["hcat", "vcat"]] = "hcat",
    enable_tqdm: Optional[bool] = False,
    output_name: Optional[str] = None,
    video_quality: Literal["low", "medium", "high"] = "high",
) -> None:
    gs_world = prediction.gaussians
    gt_img = prediction.processed_images # np, 255

    gt_img = torch.tensor(gt_img).to(gs_world.means.device).permute(0, 3, 1, 2) / 255.0
    gt_img = gt_img.unsqueeze(0)

    # if target poses are not provided, render the (smooth/interpolate) input poses
    tgt_extrs = torch.from_numpy(prediction.extrinsics).unsqueeze(0).to(gs_world.means)
    if prediction.is_metric:
        scale_factor = prediction.scale_factor
        if scale_factor is not None:
            tgt_extrs[:, :, :3, 3] /= scale_factor
    tgt_intrs = torch.from_numpy(prediction.intrinsics).unsqueeze(0).to(gs_world.means)

    H, W = prediction.depth.shape[-2:]

    # align the intrinsic with the render resolution
    pred_h, pred_w = prediction.depth.shape[-2:]
    scale_w = W / pred_w
    scale_h = H / pred_h
    tgt_intrs[:, :, 0, :] *= scale_w
    tgt_intrs[:, :, 1, :] *= scale_h

    # set the differential attributes: colors, opacity/or not, position/or not, extrinsics/or not
    gaussians_opt = Gaussians(
                nn.Parameter(gs_world.means.clone(), requires_grad=True),
                gs_world.scales.clone(),
                gs_world.rotations.clone(),
                nn.Parameter(gs_world.harmonics.clone(), requires_grad=True),
                nn.Parameter(gs_world.opacities.clone(), requires_grad=True)
            )

    # set the optimizer
    # cam_rot_delta = nn.Parameter(torch.zeros([b, v, 3], requires_grad=True, device=self.device))
    # cam_trans_delta = nn.Parameter(torch.zeros([b, v, 3], requires_grad=True, device=self.device))    
    opt_params = []
    # opt_params.append(
    #     {
    #         "params": [cam_rot_delta],
    #         "lr": self.test_cfg.rot_opt_lr,
    #     }
    # )
    # opt_params.append(
    #     {
    #         "params": [cam_trans_delta],
    #         "lr": self.test_cfg.trans_opt_lr,
    #     }
    # )
    # gaussian parameters
    # opt_params.append(
    #     {
    #         "params": [gaussians_opt.means],
    #         "lr": 0.0016,
    #     }
    # )
    # opt_params.append(
    #     {
    #         "params": [gaussians_opt.covariances],
    #         "lr": 0.001,
    #     }
    # )
    opt_params.append(
        {
            "params": [gaussians_opt.harmonics],
            "lr": 0.005,
        }
    )
    # opt_params.append(
    #     {
    #         "params": [gaussians_opt.opacities],
    #         "lr": 0.001,
    #     }
    # )

    post_optimizer = torch.optim.Adam(opt_params)

    post_opt_gs_iter = 200
    for iter in range(post_opt_gs_iter):
        post_optimizer.zero_grad(set_to_none=True)

        color, depth, alphas = run_renderer_in_chunk_w_trj_mode(
            gaussians=gaussians_opt,
            extrinsics=tgt_extrs,
            intrinsics=tgt_intrs,
            image_shape=(H, W),
            chunk_size=chunk_size,
            trj_mode="original",
            use_sh=True,
            color_mode=color_mode,
            enable_tqdm=enable_tqdm,
        )

        # set the loss
        total_loss = 0
        
        # mse loss + ssim loss
        l1loss = ((color - gt_img) ** 2).mean()
        # ssimloss = 1.0 - fused_ssim(
        #         color.permute(0, 3, 1, 2), gt_img.permute(0, 3, 1, 2), padding="valid")
        # total_loss = l1loss * 0.8 + ssimloss * 0.2
        total_loss = l1loss

        if iter % 100 == 0:
            print(f"total loss:{total_loss}")

        total_loss.backward()
        post_optimizer.step()

    gaussians_v2 = Gaussians(
            gaussians_opt.means.detach().clone(),
            gaussians_opt.scales.detach().clone(),
            gaussians_opt.rotations.detach().clone(),
            gaussians_opt.harmonics.detach().clone(),
            gaussians_opt.opacities.detach().clone())

    return gaussians_v2
