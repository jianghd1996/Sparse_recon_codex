# Three-lens alpha zoom baseline

The existing pipeline additionally writes `depth_pointcloud/long_to_close_alpha.mp4`.
It uses the same fixed canvas, 24 FPS, 161-frame default path, close-center endpoint,
and 1.25x endpoint focal extension as the point-cloud preview. Output is capped at
1080p and the input image sizes; no photo is resized in place.

The renderer backward-warps native image pixels into each target view with the
calibrated same-center homography. It composites long -> mid -> close in linear
RGB using feathered, Gaussian-smoothed source-border masks. Premultiplied alpha
avoids dark fringes; texture mipmaps reduce aliasing when images are shrunk.
Exposure/color correction is disabled. Original files remain untouched.

This is a basic geometric alpha baseline inspired by hybrid camera fusion. It
has no Fusion UNet, optical flow, learned occlusion/defocus masks, or generated
pixels. Calibration errors, focus differences, or color differences can remain
visible. It supports shared-center zoom/rotation, not camera translation or
newly exposed scene content. CPU OpenCV performs the image-domain resampling;
the existing point-cloud preview remains on GPU.

## Render without running DA3 or point-cloud reconstruction again

Use the three preprocessed images from the previous pipeline run (same content,
orientation, and crop), plus its `pointcloud_stats.json` calibration:

```bash
python run_alpha_blending.py \
  --image-dir /case/preprocessed_images \
  --camera-stats /case/depth_pointcloud/pointcloud_stats.json
```

Optional arguments: `--frames 161 --fps 24 --output /case/alpha.mp4`.
`--frames` is the final number of output frames, without an additional slowdown.
The default filename is `long_to_close_alpha.mp4` next to the statistics file.
Uniformly resized copies are supported by rescaling the cached intrinsics; a
changed crop or orientation requires recalibration.

Additional outputs:

- `long_to_close_alpha.json`: path, coverage, settings, rendering/encoding times.
- `alpha_preview/start.png`, `middle.png`, `end.png`: lossless preview frames.
- `alpha_preview/*_weights.png`: effective long/mid/close weights in R/G/B;
  mixed colors indicate transition zones, black means no coverage.

Tune `ALPHA_FEATHER_FRACTION` (default 0.08) and `ALPHA_MASK_SIGMA_FRACTION`
(default 0.01) in `DA3/src/depth_anything_3/utils/alpha_zoom.py`.
