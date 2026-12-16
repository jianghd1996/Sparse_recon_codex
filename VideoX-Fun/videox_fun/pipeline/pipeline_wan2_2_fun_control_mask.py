"""Direct coverage conditioning with whole-video native VAE GT endpoints."""

import torch
from einops import rearrange
from torch.nn import functional as F

from .pipeline_wan2_2_fun_control_infer_wjx_stream_light import (
    Wan2_2FunControlPipeline_infer as _ControlPipeline,
    resize_mask,
)
from .standard_wan_vae import StandardWanVaeCodec


def prepare_control_coverage(video, mask_video, control, coverage, height, width, num_frames=None):
    """Align DA3 coverage to target RGB size before latent packing.

    Control RGB/coverage start on the render grid, while GT RGB/mask already
    use the output grid. The parent pipeline resizes control RGB independently.
    """
    shapes = {name: tuple(value.shape) if isinstance(value, torch.Tensor) else None
              for name, value in (("GT", video), ("GT mask", mask_video),
                                  ("control", control), ("coverage", coverage))}
    if any(not isinstance(value, torch.Tensor) or value.ndim != 5
           for value in (video, mask_video, control, coverage)):
        raise ValueError(f"Expected 5-D GT/control videos and masks, got {shapes}")
    if video.shape[1] != 3 or control.shape[1] != 3 or coverage.shape[1] != 1:
        raise ValueError(f"Expected RGB videos and single-channel coverage, got {shapes}")
    if video.shape[0] != control.shape[0] or video.shape[2] != control.shape[2]:
        raise ValueError(f"GT and control batch/frame counts differ: {shapes}")
    if coverage.shape != (control.shape[0], 1, *control.shape[2:]):
        raise ValueError(f"Coverage must match the original control render grid: {shapes}")
    if mask_video.shape != (video.shape[0], 1, *video.shape[2:]):
        raise ValueError(f"GT mask must match GT endpoint video: {shapes}")
    if tuple(video.shape[-2:]) != (height, width):
        raise ValueError(f"GT endpoint video must use target size {(height, width)}: {shapes}")
    if num_frames is not None and video.shape[2] != num_frames:
        raise ValueError(f"Expected {num_frames} frames, got {shapes}")
    if tuple(coverage.shape[-2:]) != (height, width):
        # Preserve uint8/CPU storage; do not allocate a float full-video copy.
        b, _, frames, h, w = coverage.shape
        images = coverage.detach().cpu().transpose(1, 2).reshape(b * frames, 1, h, w)
        images = F.interpolate(images, size=(height, width), mode="nearest")
        coverage = images.reshape(b, frames, 1, height, width).transpose(1, 2)
    return coverage


class Wan2_2FunControlPipeline_infer(StandardWanVaeCodec, _ControlPipeline):
    @torch.inference_mode()
    def __call__(self, *args, control_mask=None, **kwargs):
        if control_mask is None:
            raise ValueError("A rendered coverage mask is required; rerun DA3")
        control = kwargs.get("control_video")
        video = kwargs.get("video")
        mask_video = kwargs.get("mask_video")
        target_h = kwargs.get("height", video.shape[-2] if video is not None else None)
        target_w = kwargs.get("width", video.shape[-1] if video is not None else None)
        control_mask = prepare_control_coverage(
            video, mask_video, control, control_mask, target_h, target_w,
            kwargs.get("num_frames"),
        )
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


