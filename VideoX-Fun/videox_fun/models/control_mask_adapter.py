"""Direct control48 + coverage4 + whole-video GT endpoints48 conditioning.

The legacy install/load function names are kept for predictor imports. No CNN
is created, loaded or applied in this experiment.
"""

import types

import torch
from torch.nn import functional as F


def pack_control_mask(mask, latent):
    """White=covered, black=missing; reproduce the training 4-frame packing."""
    if mask.ndim != 5 or mask.shape[1] != 1 or mask.shape[2] < 1:
        raise ValueError(f"Expected control mask [B,1,F,H,W], got {mask.shape}")
    if (mask.shape[2] - 1) % 4:
        raise ValueError("Control mask length must be 4n+1")
    # Match training's condition dtype before temporal packing/interpolation.
    # Keep full-resolution masks on CPU; transfer only the small packed latent.
    mask = mask.detach().to(device="cpu", dtype=latent.dtype)
    if not torch.isfinite(mask).all():
        raise ValueError("Control mask contains non-finite values")
    if mask.max() > 1:
        mask = mask / 255.0
    mask = mask.clamp(0, 1)
    mask = torch.cat([mask[:, :, :1].repeat_interleave(4, dim=2), mask[:, :, 1:]], dim=2)
    b, _, frames, h, w = mask.shape
    mask = mask.reshape(b, frames // 4, 4, h, w).transpose(1, 2)
    if mask.shape[2] != latent.shape[2]:
        raise ValueError(f"Control mask / latent temporal mismatch: {mask.shape} vs {latent.shape}")
    # Match resize_mask(..., process_first_frame_only=True) in the trainer.
    size = latent.shape[-2:]
    first = F.interpolate(mask[:, :, :1], size=(1, *size), mode="trilinear", align_corners=False)
    if mask.shape[2] > 1:
        rest = F.interpolate(mask[:, :, 1:], size=(mask.shape[2] - 1, *size),
                             mode="trilinear", align_corners=False)
        mask = torch.cat([first, rest], dim=2)
    else:
        mask = first
    if latent.shape[0] % mask.shape[0]:
        raise ValueError("Control mask batch does not match diffusion batch")
    mask = mask.repeat(latent.shape[0] // mask.shape[0], 1, 1, 1, 1)
    return mask.to(device=latent.device, dtype=latent.dtype)


def install_control_mask_adapter(transformer):
    """Replace GT availability4 with coverage4, leaving control48 and GT48 intact."""
    if getattr(transformer, "_control_mask_installed", False):
        return
    channels = transformer.out_dim
    if channels != 48 or transformer.patch_embedding.in_channels != 148:
        raise ValueError("Direct mask conditioning requires Wan2.2 5B Control (148 channels)")
    original_forward = transformer.forward

    def forward_with_control_mask(self, *args, **kwargs):
        y = kwargs.get("y")
        mask_video = getattr(self, "_control_mask_video", None)
        if mask_video is None or not isinstance(y, torch.Tensor):
            raise ValueError("Mask Control forward requires coverage and tensor conditioning")
        if y.ndim != 5 or y.shape[1] != 100:
            raise ValueError(f"Expected control48 + GT availability4 + GT endpoints48, got {y.shape}")
        control = y[:, :48]
        key = (tuple(control.shape), control.device, control.dtype)
        cache = getattr(self, "_control_mask_cache", None)
        if cache is None or cache[0] != key:
            self._control_mask_cache = (key, pack_control_mask(mask_video, control))
        packed = self._control_mask_cache[1]
        # Latest training convention: replace the mask slot; never transform
        # control features or append another four channels.
        kwargs["y"] = torch.cat([control, packed, y[:, 52:]], dim=1)
        # Endpoint-only training has no additional reference-image token prefix.
        kwargs["full_ref"] = None
        return original_forward(*args, **kwargs)

    transformer.forward = types.MethodType(forward_with_control_mask, transformer)
    transformer._control_mask_installed = True
    transformer._control_mask_video = None
    transformer._control_mask_cache = None


def load_control_mask_checkpoint(pipeline, path, multiplier=1.0, lora_alpha=32):
    """Merge pure LoRA weights from experiment/control-mask-gt-endpoints."""
    from safetensors.torch import load_file

    state = load_file(path, device="cpu")
    if any("control_mask_adapter." in key for key in state):
        raise ValueError(
            "CNN+LoRA checkpoint is incompatible with direct coverage conditioning; "
            "use LoRA from VideoX-Fun experiment/control-mask-gt-endpoints"
        )
    lora = state
    if not any("lora_" in key for key in lora):
        raise ValueError("Checkpoint must contain endpoint-experiment LoRA weights")
    # PEFT's saved A/B tensors omit lora_alpha. The training launcher uses
    # alpha=32 / rank=64; without that factor the update would be doubled.
    groups = {}
    suffixes = {".lora_A.weight": "down", ".lora_A.default.weight": "down",
                ".lora_down.weight": "down", ".lora_B.weight": "up",
                ".lora_B.default.weight": "up", ".lora_up.weight": "up",
                ".alpha": "alpha"}
    for key, value in lora.items():
        for suffix, kind in suffixes.items():
            if key.endswith(suffix):
                name = key[:-len(suffix)]
                for prefix in ("base_model.model.", "diffusion_model.", "transformer."):
                    if name.startswith(prefix):
                        name = name[len(prefix):]
                groups.setdefault(name, {})[kind] = value
                break
        else:
            raise ValueError(f"Unsupported mask checkpoint key: {key}")
    updates = []
    for name, pair in groups.items():
        if "down" not in pair or "up" not in pair:
            raise ValueError(f"Incomplete LoRA pair: {name}")
        layer = pipeline.transformer.get_submodule(name)
        down, up = pair["down"], pair["up"]
        if (down.ndim != 2 or up.ndim != 2 or up.shape[1] != down.shape[0]
                or layer.weight.shape != (up.shape[0], down.shape[1])):
            raise ValueError(f"LoRA shape mismatch: {name}")
        updates.append((layer, up, down, float(pair.get("alpha", lora_alpha)) / down.shape[0]))
    # Validate every key first: never silently skip an incompatible trained layer.
    with torch.no_grad():
        for layer, up, down, scale in updates:
            delta = up.float() @ down.float()
            weight = layer.weight
            weight.copy_((weight.float() + multiplier * scale * delta.to(weight.device)).to(weight.dtype))
    return pipeline


