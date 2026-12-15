# Alpha video -> DA3 -> 3DGS experiment

Run `python run_test_alpha_recon.py` on the existing server environment. The entry
uses the same `work_dir`, `run_list=[]`, and `skip_list` batch style. It defaults
to `/mnt/DataPart/PrivateSpace/jianghongda/data/00_1209_long_mid_short/`.

The implementation stays on `experiment/three-lens-trajectories`; existing alpha
and point-cloud entrypoints continue to work independently.

## Stages

1. Load source calibration from `<case>/depth_pointcloud/pointcloud_stats.json`.
   The same preprocessed photos are preferred via recorded input paths. Older
   results fall back to `image_icc`, `image_three_lens`, then `image`. To force a
   specific preprocessing directory, set `image_subdir` in the new pipeline's
   configuration. Original photos are not modified.
2. Generate `alpha_reconstruction/alpha.mp4`: 161 frames, 24 FPS, the current
   close-centered 1.25x endpoint. Save 40 uniformly sampled RGB frames directly
   as lossless PNG while rendering, including both endpoints. No MP4 decoding,
   odd-size padding, or JPEG re-encoding enters the training images.
3. Append resized copies of long, mid, and close as separate input PNGs without
   consuming the generated-frame budget: default **40 + 3 = 43 images**.
4. Run a **new multi-frame DA3 inference** on all 43 images at process resolution
   540, with Gaussian inference disabled. Do not supply known alpha path poses or
   intrinsics; this stage estimates its own cameras/depths as requested.
5. Backproject DA3 depths using their matching predicted intrinsics/poses. Export
   at most 300,000 deterministic initialization points and every camera in standard
   trackless COLMAP binary format plus `points3D.ply`. Image dimensions and camera
   intrinsics agree with the saved training images. No Rig/Frame APIs are used.
6. Offload DA3 to CPU, then call the deployed `Reconstruction_full.Reconstruction`
   with the same contract used by `pipeline_service_debug.py`: `circle=0`,
   `max_frames=43`, `use_exists_only=True`. This prevents further frame sampling.

If a fresh case has no cached calibration, a single-long-view DA3 bootstrap and
lens matching run first to obtain source cameras. This preliminary calibration
is distinct from the multi-frame reconstruction inference after video generation.
Its cache is saved inside `alpha_reconstruction/source_cameras.json`.

## Configuration in run_test_alpha_recon.py

- `sample_count`: generated training frames; original inputs are extra.
- `video_length`, `video_fps`: alpha video frame count and playback FPS.
- `include_input_images`: append the three originals, default true.
- `da3_process_res`: multi-frame DA3 resolution, default 540.
- `max_init_points`: total sparse initialization point cap, default 300000.
- `run_3dgs_iter`: false exports DA3 geometry/cameras without running optimization.

The model path stays inside the pipeline and matches the existing DA3 wrapper:
`Cloud_Models/Saliency-Face-DA3/besthumanmodel_lr1e_6_ckpt2.pt`.
The existing full DA3 source/dependencies, model checkpoint, CUDA environment,
and `Reconstruction_full` extension must be present on the server.

## Outputs

- `alpha_reconstruction/alpha.mp4`, `alpha.json`, `alpha_preview/`.
- `alpha_reconstruction/image/`: exactly the sampled alpha and extra input PNGs.
- `alpha_reconstruction/training_manifest.json`: explicit frame indices/names/counts.
- `alpha_reconstruction/sparse/0/`: cameras.bin, images.bin, points3D.bin, points3D.ply.
- `alpha_reconstruction/da3_cameras.npz`, `da3_export.json`: estimated cameras,
  initialization counts, and estimated camera-center spread.
- `alpha_reconstruction/run_report.json`: stage status and timings, including failures.
- `export_alpha_reconstruction/`: outputs from the existing reconstruction optimizer.

Each run reuses fixed directories and replaces this experiment's generated
`alpha_*.png`/`input_*.png` training files. Original photos, source point-cloud
results, and the prior alpha baseline are retained for comparison. Failed DA3
runs do not invoke reconstruction; errors and timings are recorded.

This is a feasibility experiment: a shared-center zoom sequence has no new
translational parallax. Any depth and newly estimated camera translations depend
on DA3 priors, not additional observed stereo geometry. Reconstruction quality
must be judged from the server's output, especially away from the zoom path.

## GPU selection and initialization

This pipeline uses a single GPU. The entry sets `CUDA_VISIBLE_DEVICES=2` only
when that variable is absent, before importing pipeline/model modules. An
explicit shell selection is preserved, for example:

```bash
CUDA_VISIBLE_DEVICES=4 python run_test_alpha_recon.py
```

Keep the JSON `device` as `"cuda:0"`: it refers to the first **visible** device,
not the physical GPU number from nvidia-smi. Initialization/allocation is checked
once before the batch starts, so CUDA errors no longer waste alpha rendering
for each case. Direct pipeline callers are also checked before video generation;
they should set their visibility in the shell before Python starts.

If you see a lazy CUDA initialization assertion such as `device=7, num_gpus=7`,
restart Python and expose only one known-working GPU. This error indicates an
inconsistent device enumeration/index during initialization; it is not evidence
of an alpha renderer, DA3 OOM, or NCCL communication failure. If a single-device
process still fails, inspect that GPU/driver state with nvidia-smi. The code does
not attempt to repair the driver or silently switch to another GPU.

The server GPU 7 is known faulty. Use a working physical GPU from 2 through 6;
the default is physical GPU 2. No NCCL or multi-GPU parallelism is used here.
