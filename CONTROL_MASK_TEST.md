# Direct control coverage + GT endpoint inference

Branch: `experiment/video-control-mask`. This version matches the training
convention in VideoX-Fun `experiment/control-mask-gt-endpoints`.

## Models

- BF16 base model: `Cloud_Models/Wan2.2-Fun-5B-Control/`
- Pure LoRA: `Cloud_Models/lora_ckpts/control-mask-gt-endpoints.safetensors`
- Prompt embeddings: `Cloud_Models/Wan2.2-Fun-5B-Control/prompt.pt`

Place the new endpoint-training LoRA at the configured path, or update
`pipeline_service_debug.py` to the actual checkpoint filename. Old CNN+LoRA
checkpoints are rejected before any weight merge. LoRA rank/alpha scaling
continues to use alpha=32 as fallback; explicit saved alpha takes precedence.
Optional JSON settings remain:

```json
{"video_lora_weight": 1.0, "video_lora_alpha": 32}
```

## Conditioning

The exact patch-embedding input order is:

`noise48 + original-control48 + coverage-mask4 + GT-endpoint-latents48 = 148`

Control features pass through directly. No CNN adapter is created or applied.
Coverage occupies the former GT-availability mask slot, matching this experiment's
training. It is never concatenated as an extra four channels.

The coverage mask comes from the same DA3 rasterization and frame sequence as
the control RGB video. White/255 is covered, black/0 is missing; actual black RGB
surfaces remain covered. Packing repeats the first frame four times, groups
frames into four channels and resizes to the native VAE latent grid.

Each segment uses its assigned first and last source images at frame 0 and
frame F-1. The normalized RGB condition keeps these two frames and zeros all
interior frames. The native Wan VAE encodes this complete video with posterior
`mode()`; endpoints are not encoded separately and then tiled into latent
positions. The temporary GT mask still controls image masking and the existing
first-frame diffusion anchor, but its four packed channels are replaced with
coverage before the transformer consumes them.

No additional `ref_image` token prefix enters the transformer. The native VAE,
full attention, worker segmentation, CPU/VAE offload settings, trajectory
planning and reconstruction stages continue to use the existing service flow.
`video_batch_size=1` is still required; GPU workers run separate segments.

## Run

Use the existing `run_test_service.py` entry point (8 inference steps).
For fresh inputs, run DA3 and video generation together so RGB, masks and the
trajectory plan align. With `debug=true`, inspect:

- `3dgs_render/gs_render.mp4`
- `3dgs_render/gs_render_mask.mp4`
- `gen_video/result.mp4`

CPU checks:

```bash
python tests/test_control_mask_adapter.py
```

They check coverage packing/CFG, exact 148-channel layout, unchanged control
and GT latents, disabled reference prefix, whole-video masked VAE inputs, and
pure-LoRA alpha scaling. Full diffusion and CUDA rasterization require the
target model weights and GPU server.

## Match the training validation settings

The Control worker now loads `VideoX-Fun/config/wan2.2/wan_control_mask_gt_endpoints.yaml`,
copied from the endpoint-training config: FlowMatchEuler, shift=5,
dynamic shifting disabled, native Wan VAE temporal/spatial ratios 4/16.

The video-generation CFG default is 4.5, as in training `log_validation`.
The previous service payload hardcoded 0.0, disabling classifier-free guidance.
Use `"video_guidance_scale": 0.0` to compare the previous sampling setting.
This change enables the second CFG prediction, with corresponding inference cost.

`video_prompt_embed_path` optionally selects a case-specific cache containing
`prompt` and `negative` tensors. Otherwise the shared `prompt.pt` is used.
Training validation encodes each GT video's own caption, so a shared cache does
not reproduce its text conditioning. CFG alignment alone does not eliminate that
difference or prove the cause of a visual artifact.

Coverage is converted to the condition activation dtype before packing and
trilinear interpolation, as in the BF16 trainer. CPU regression checks compare
the actual train/validation/inference condition-preparation code using a
deterministic surrogate encoder; they do not validate full VAE/DiT weights.
The native DiT/VAE source filenames and scheduler config are logged at startup
because those native model modules are supplied by the runtime installation.

