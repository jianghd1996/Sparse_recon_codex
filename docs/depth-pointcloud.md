# Current experiment: depth-only long + mid + close point cloud

Branch: `experiment/three-lens-trajectories`.
Run the existing `run_test_service.py` with `run_DA3=true` and
`run_livephoto=false`, `run_gen_video=false`, `run_3dgs_iter=false`.
The pipeline rejects enabling the old model / optimization stages in this version.

Inputs are exactly `image/long.jpg`, `image/mid.jpg` and `image/close.jpg`.
The originals are staged in `image_three_lens` before preprocessing.
The former minimum-resolution image alignment is skipped, so different input
image sizes are retained. ICC conversion remains independent and preserves size. ICC handling
and the existing input preprocessing settings remain in effect.

## Data flow

1. DA3 predicts depth and camera calibration from **long only**, with
   `infer_gs=False`, no Gaussian head output and no automatic export.
2. Upsample the predicted depth to the original long image resolution: bilinear
   interpolation only inside continuous valid cells, nearest-neighbor samples
   at discontinuities / invalid cells. Scale K per axis to match that grid.
   Back-project each finite positive native-grid depth pixel with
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
5. Save plain binary XYZRGB PLY and render with a PyTorch CUDA Z-buffer. Each output
   pixel shows the nearest point; exact-depth ties favor later samples (close over mid over long).
   There are no opacity, scale, rotation, SH, Gaussian density or alpha layers.
6. Render three views at their respective original image resolutions. Render a
   long-to-close video at long's original resolution and 24 FPS, streaming frames
   directly to MP4. `VIDEO_SLOWDOWN=2.0` increases path samples: `view_num=81`
   gives 161 output frames (about 6.7 seconds rather than 3.4 seconds).

DA3 nested-model output depth and extrinsic translations are scaled together.
They are used directly: the Gaussian-specific translation / scale_factor
conversion does **not** apply.

The code uses only DA3 for depth, plus NumPy, SciPy, OpenCV and Pillow for point-cloud construction / output and PyTorch CUDA for rasterization. It does not call gsplat or run any video diffusion / 3DGS
optimization. Older Gaussian utilities remain in the repository for reference.

## Outputs

All new outputs are under `<case>/depth_pointcloud/`, separate from old
`3dgs_render` files:

| File | Content |
| --- | --- |
| `long_only.ply` | Long depth points with long RGB |
| `long_mid.ply` | Intermediate long + mid point cloud, before close |
| `long_mid_close.ply` | Final three-image point cloud, pixel RGB |
| `long_depth.npy` | Original DA3 predicted depth (normally longest side 840) |
| `long_depth_native.npy` | Depth upsampled to original long image size |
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

Tune `MAX_MID_POINTS`, `MAX_CLOSE_POINTS`, `MAX_RELATIVE_DEPTH_JUMP`, `POINT_RADIUS` and `VIDEO_SLOWDOWN` in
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


## Native-resolution output and slower playback

Every input remains at its own resolution before matching; there is no resize to
whichever camera has the smallest image. Still PNGs and comparisons use that
camera's native pixel size and native intrinsics. The video uses a fixed canvas
at long's native size; the other lens intrinsics are scaled to that canvas to
retain their field of view (different aspect ratios map to the fixed canvas).
Odd video dimensions are padded by one pixel if required by the codec.

The native long cloud contains one point for every finite positive pixel in
`long_depth_native.npy`. Upsampling does not create measured geometric detail:
geometry accuracy remains limited by the original DA3 prediction. Higher point
counts and native-size renders require more preprocessing time and GPU memory. Per-lens extra
sample caps remain in effect for mid / close. Native depth upsampling works in
row chunks to avoid creating full-image interpolation-weight tensors.

`pointcloud_stats.json` records original `depth_hw`, `native_depth_hw`, each
camera's `render_hw`, `video_hw`, actual `video_frames`, FPS and slowdown factor.
Set `VIDEO_SLOWDOWN=1.0` to recover the previous path duration; the FPS stays 24.


## GPU point-cloud renderer

Still images and zoom videos now use `pointcloud_gpu.py` on the same CUDA device
as DA3. Model inference is offloaded before rendering. XYZRGB tensors are
uploaded once for each retained stage (long, long+mid, full three-lens cloud).
The final scene is reused for every video frame; there are no per-frame scene
uploads or CPU point projection / Z-buffer operations.

Rendering uses PyTorch `scatter_reduce_`: minimum camera-space Z, then maximum
point index among exact-depth ties. The latter preserves close-over-mid-over-long
priority. Projection is chunked, valid projections are reused by both passes,
and image-sized depth / winner buffers are cached. A 3x3 footprint at radius 1,
native output sizes and the slower 161-frame / 24-FPS video stay unchanged.
No gsplat, Gaussian fields or custom CUDA extension compilation is required.

Only finished RGB frames are copied back for OpenCV encoding. Preview depth is
also downloaded when saving depth / coverage images; video frames omit that
transfer. The log and `long_to_close.json` separate render+download time from CPU
encoding time. `pointcloud_stats.json` records `render_backend=torch_scatter`
and the resolved `render_device`, normally `cuda:0`.

CUDA is required by default, with no silent CPU fallback. An explicit CPU device
exists only for numerical regression tests. Video encoding and PNG / PLY writing
remain on CPU. Renderer tensors are released at the end or on error.

Tests compare Torch and NumPy rasterization, including chunk boundaries, invalid
points, off-center intrinsics, occlusion, exact-depth ties and buffer reuse. The
same numerical test runs on CUDA when available:

```bash
python -m unittest discover -s tests -p test_pointcloud_gpu.py -v
```
