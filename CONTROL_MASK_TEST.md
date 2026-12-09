# Control-mask CNN video generation

Branch: `experiment/video-control-mask`, based on `experiment/video-dit-batch2`.
The original trajectory planner, LivePhoto stage and reconstruction stages remain.

## Models

- Base: `Cloud_Models/Wan2.2-Fun-5B-Control/`
- Combined CNN + LoRA: `Cloud_Models/lora_ckpts/mask-cnn-6500.safetensors`
- Prompt embeddings: `Cloud_Models/Wan2.2-Fun-5B-Control/prompt.pt`

Video generation uses the original BF16 Control transformer, full attention and
native Wan2.2 VAE. It does not load the old SLA/INT8 checkpoint or LightVAE for
this stage. LivePhoto retains its original predictor and model configuration.
The first implementation requires `video_batch_size=1`; separate workers still
process separate video segments on multiple GPUs.

`run_test_service.py` uses 8 inference steps. Existing CPU/VAE offload and debug
switches continue to apply. Optional JSON settings:

```json
{"video_lora_weight": 1.0, "video_lora_alpha": 32}
```

The training launcher uses PEFT rank 64 / alpha 32. PEFT A/B checkpoint tensors
usually omit alpha, so this loader applies `alpha/rank` explicitly. An alpha
stored in the checkpoint takes precedence. CNN parameters are loaded strictly
and are never multiplied by the LoRA weight. Unsupported keys, missing CNN
parameters and incompatible LoRA pairs raise errors instead of being skipped.

## Masks

Masks come from the same Gaussian rasterization as the control RGB frames,
using the uploaded renderer's alpha/depth filter. Fully uncovered zero-alpha
pixels are always missing, including pixels with depth zero. A real black
surface with valid coverage remains known. Alpha is a coverage heuristic, not
a correctness label for the generated geometry.

Masks remain single-channel uint8 in shared CPU memory: 0 = missing, 255 = known.
Their frame order and segment boundaries match RGB exactly. CNN input packing
repeats the first frame four times, packs four temporal channels, and resizes
to the control latent grid, matching training. The resulting DiT layout is:

`noise48 + encoded-control48 + coverage-mask4 + endpoint-latents48 = 148`

The existing first/last frame latent conditions and endpoint blending are kept.
The old inpaint-mask slot is replaced by the coverage-mask slot at the DiT input;
both masks are not appended together. No RGB black-pixel fallback is used.

With `debug=true`, inspect:

- `3dgs_render/gs_render.mp4`
- `3dgs_render/gs_render_mask.mp4`
- `gen_video/result.mp4` and the per-segment generated videos

Enable `run_DA3=true` and `run_gen_video=true` for the first test so RGB, masks,
poses and sampling all use a fresh common trajectory plan. Keep original input
images in `image/`. Run with the same service entry point as before.

## Validation

Run CPU weight/layout checks with:

```bash
python tests/test_control_mask_adapter.py
```

These tests do not need diffusion weights or a GPU. Full checkpoint inference
and CUDA rasterization must be verified on the target server.
