"""Direct coverage conditioning with whole-video native VAE GT endpoints."""

import torch
from einops import rearrange

from .pipeline_wan2_2_fun_control_infer_wjx_stream_light import (
    Wan2_2FunControlPipeline_infer as _ControlPipeline,
    resize_mask,
)
from .standard_wan_vae import StandardWanVaeCodec


class Wan2_2FunControlPipeline_infer(StandardWanVaeCodec, _ControlPipeline):
    @torch.inference_mode()
    def __call__(self, *args, control_mask=None, **kwargs):
        if control_mask is None:
            raise ValueError("A rendered coverage mask is required; rerun DA3")
        control = kwargs.get("control_video")
        if control is None or control_mask.ndim != 5 or control_mask.shape[1] != 1:
            raise ValueError("Expected control RGB and a [B,1,F,H,W] coverage mask")
        if control_mask.shape[0] != control.shape[0] or control_mask.shape[2] != control.shape[2]:
            raise ValueError("RGB and coverage mask must have the same batch and frame count")
        video = kwargs.get("video")
        mask_video = kwargs.get("mask_video")
        if (video is None or mask_video is None or video.ndim != 5
                or video.shape != control.shape
                or mask_video.shape != (video.shape[0], 1, *video.shape[2:])):
            raise ValueError("GT endpoint video/mask must align with control [B,3,F,H,W]")
        if kwargs.get("ref_image") is not None or kwargs.get("start_image") is not None:
            raise ValueError("Endpoint experiment requires video+mask, without extra image branches")
        if kwargs.get("control_camera_video") is not None:
            raise ValueError("Endpoint experiment requires direct RGB control")
        if (torch.any(mask_video[:, :, :1] != 0)
                or torch.any(mask_video[:, :, -1:] != 0)
                or torch.any(mask_video[:, :, 1:-1] != 255)):
            raise ValueError("GT mask must keep exactly the first and last frames known")
        transformer = self.transformer
        if getattr(transformer, "_control_mask_video", None) is not None:
            raise RuntimeError("Concurrent calls to the persistent mask pipeline are not supported")
        transformer._control_mask_video = control_mask
        transformer._control_mask_cache = None
        try:
            return super().__call__(*args, **kwargs)
        finally:
            transformer._control_mask_video = None
            transformer._control_mask_cache = None

    def _ensure_mask_cache(self, *args, **kwargs):
        # The native VAE encodes the complete condition on every invocation.
        # Keep the old call signature for the worker warmup and diffusion loop.
        return None

    def _prepare_mask_and_latents(
        self, init_video, mask_video, video_length, height, width, batch_size,
        weight_dtype, device, generator, do_classifier_free_guidance,
    ):
        mask_condition = self.mask_processor.preprocess(
            rearrange(mask_video, "b c f h w -> (b f) c h w"),
            height=height, width=width,
        )
        mask_condition = rearrange(
            mask_condition, "(b f) c h w -> b c f h w", f=video_length,
        ).to(device=device, dtype=weight_dtype)
        masked_video = init_video * (mask_condition < 0.5)
        masked_video_latents = self.encode_videos_streaming(masked_video)
        # Match the existing Wan condition layout: four mask channels for the
        # temporal compression groups, with the first frame repeated.
        mask_for_latent = torch.cat([
            mask_condition[:, :, :1].repeat_interleave(4, dim=2),
            mask_condition[:, :, 1:],
        ], dim=2)
        groups = mask_for_latent.shape[2] // 4
        mask_for_latent = mask_for_latent.reshape(
            mask_condition.shape[0], groups, 4, height, width,
        ).transpose(1, 2)
        mask_latents = resize_mask(
            1 - mask_for_latent, masked_video_latents, True,
        ).to(device=device, dtype=weight_dtype)
        return mask_condition, masked_video_latents, mask_latents

