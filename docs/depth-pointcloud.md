# Current experiment: depth-only long + mid + close point cloud

Branch: `experiment/three-lens-trajectories`.
Run the existing `run_test_service.py` with `run_DA3=true` and
`run_livephoto=false`, `run_gen_video=false`, `run_3dgs_iter=false`.
The pipeline rejects enabling the old model / optimization stages in this version.

Inputs are exactly `image/long.jpg`, `image/mid.jpg` and `image/close.jpg`.
The originals are staged in `image_three_lens` before preprocessing. ICC handling
and the existing input preprocessing settings remain in effect.

## Data flow

1. DA3 predicts depth and camera calibration from **long only**, with
   `infer_gs=False`, no Gaussian head output and no automatic export.
2. Back-project each finite positive depth pixel with
   `X_camera = Z * inv(K) @ [u,v,1]`, then transform to world coordinates.
   Z is optical-axis depth, not distance along a normalized ray.
3. Sample RGB directly from the long image. Estimate the mid/close cameras using the
   existing mutual-SIFT / RANSAC / zero-skew camera fitting implementation.
   Cameras share an optical center and may have slight rotation differences.
4. First project mid colors and add mid surface samples; then apply close colors
   and add close samples. Each stage feathers its border into the previous
   lenses, so close borders inherit mid colors rather than reverting to long.
   Caps are `MAX_MID_POINTS=1000000` and `MAX_CLOSE_POINTS=1000000`, separately.
   Both lenses sample only the same long depth surface. Bilinear depth interpolation rejects invalid cells and cells
   with over 5% relative depth variation.
5. Save plain binary XYZRGB PLY and render with a CPU Z-buffer. Each output
   pixel shows the nearest point; exact-depth ties favor later samples (close over mid over long).
   There are no opacity, scale, rotation, SH, Gaussian density or alpha layers.
6. Render three original-camera views and an 81-frame (run `view_num`), 24-FPS
   long-to-close video, streaming frames directly to MP4.

DA3 nested-model output depth and extrinsic translations are scaled together.
They are used directly: the Gaussian-specific translation / scale_factor
conversion does **not** apply.

The code uses only DA3 for depth, plus NumPy, SciPy, OpenCV and Pillow for the
point-cloud flow. It does not call gsplat or run any video diffusion / 3DGS
optimization. Older Gaussian utilities remain in the repository for reference.

## Outputs

All new outputs are under `<case>/depth_pointcloud/`, separate from old
`3dgs_render` files:

| File | Content |
| --- | --- |
| `long_only.ply` | Long depth points with long RGB |
| `long_mid.ply` | Intermediate long + mid point cloud, before close |
| `long_mid_close.ply` | Final three-image point cloud, pixel RGB |
| `long_depth.npy` | Original DA3 predicted depth |
| `long_depth.png` | Grayscale depth visualization, percentile normalized |
| `preview/long.png`, `preview/mid.png`, `preview/close.png` | Z-buffer renders of final fused cloud |
| `preview/*_long_only.png` | Baseline renders of long-only cloud |
| `preview/*_long_mid.png` | Intermediate long + mid renders |
| `preview/*_compare.png` | Input / long-only / long+mid / long+mid+close |
| `preview/*_coverage.png` | White=rendered point, black=uncovered |
| `preview/*_depth.npy` | Rendered Z-buffer; uncovered pixels contain infinity |
| `long_to_close.mp4` | Pure point-cloud camera / focal transition from long to close |
| `long_to_close.json` | Video camera calibration per frame |
| `pointcloud_stats.json` | Match diagnostics, point counts, calibration and coverage |

PLY contains only `x,y,z` float32 and `red,green,blue` uint8. Use a point-cloud
viewer rather than treating these as Gaussian PLY files.

Tune `MAX_MID_POINTS`, `MAX_CLOSE_POINTS`, `MAX_RELATIVE_DEPTH_JUMP` and `POINT_RADIUS` in
`DA3/src/depth_anything_3/utils/depth_pointcloud.py`.
Default point radius 1 covers a 3x3-pixel render footprint; radius 0 gives exact
single-pixel points. Point size affects displayed coverage, not exported XYZRGB.
This version preserves raw photo colors with boundary feathering; it does not
perform exposure matching or recover geometry absent from long depth.

## Validation

```bash
python -m unittest discover -s tests -p test_depth_pointcloud.py -v
python -m unittest discover -s tests -v
```

CPU tests include projection/back-projection, invalid / discontinuous depth,
pixel colors, ordinary PLY layout, nearest-depth occlusion, point radius,
depth-only model orchestration and a complete synthetic export / MP4 readback.
Real DA3 GPU inference and scene-specific image matching require a server run.


## Cross-focal-length matching fallback

Direct pairs remain preferred. If a full-image pair fails, the matcher retries
center crops of the source (1.5x, 2x, 3x, 4x, 6x, 8x), resized to comparable target
matching resolution. Crop offsets, scale, source intrinsics and diagnostic
homographies are converted consistently back to original pixel coordinates.
The mutual-match, 20-inlier, coverage and reprojection-error requirements are
unchanged; this does not accept an unverified camera when SIFT returns zero.

If long-to-close cannot be matched, calibration can use long-to-mid-to-close.
If long-to-mid fails but long-to-close succeeds, close can likewise bridge mid.
Each relative rotation is composed with the calibrated source pose, preserving
a shared optical center. No guessed focal length or independent depth is used.

The console names each attempted image pair and the accepted path. Successful
`pointcloud_stats.json` alignment entries include `path`, `source_image`,
`pair_attempts` and `homography_long_to_target`. If no verified path is possible,
the failure JSON includes all failed pairs and each crop / fit diagnostic.
