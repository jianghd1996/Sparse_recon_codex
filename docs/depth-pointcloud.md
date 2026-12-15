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
6. Render three views within a 1080p bounding box, preserving aspect ratio. Render a
   long-to-close video at long's aspect ratio, fitted to 1080p and 24 FPS, streaming frames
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
The NumPy reference renderer retains a fixed pixel radius for tests. Production
CUDA rendering uses projected world-space radii (see below). Point size affects
displayed coverage, not exported XYZRGB positions or colors.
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
whichever camera has the smallest image. Still PNGs and comparisons fit landscape images to 1920x1080 and portrait
images to 1080x1920 without distorting aspect ratio or enlarging small inputs.
Intrinsics are scaled consistently to the render size. The video uses a fixed canvas
at long's aspect ratio fitted to the 1080p box; the other lens intrinsics are scaled to that canvas to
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
and image-sized depth / winner buffers are cached. The current production renderer uses adaptive circular footprints, a 1080p
output bound, and the slower 161-frame / 24-FPS video.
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


## Perspective-scaled point sizes

Each sampled point now has a physical support radius derived from its source
pixel spacing and reference camera depth. Long-grid points use their native
long pixel spacing; mid/close points use the actual source sampling stride.
`WORLD_RADIUS_SCALE=1.25` controls the support size. The CUDA renderer projects it:

`screen_radius = sqrt(fx * fy) * world_radius / camera_Z`

Moving toward a point or increasing focal length makes its footprint larger.
Current limits are `MIN_PIXEL_RADIUS=1.5`, `MAX_PIXEL_RADIUS=8.0` to avoid tiny
isolated dots and unbounded foreground expansion. Radii remain floating-point;
integer radius bins only bound the circular rasterization work. Coverage is
computed using the true subpixel center and continuous radius. The nearest-Z
buffer and higher-detail tie priority remain in effect.

GPU points / colors / world radii remain resident. Only valid projected points
are grouped by radius; larger raster loops apply only to groups needing them.
`point_world_radii.npy` stores the final per-point radii beside the ordinary
XYZRGB PLY. The PLY itself does not gain Gaussian fields or opacity.
`pointcloud_stats.json` records `point_size_mode`, `world_radius_scale`,
`point_radius_px_bounds` and actual `render_hw` / `video_hw`.

Image-space reprojection with alpha blending is a separate proposed preview;
it is not enabled in this version. This version completes the perspective-scaled
point-cloud renderer first.


## Region replacement instead of coarse/fine overlap

The current point cloud replaces valid interior coverage sequentially: mid over
long, then close over long/mid. For each coarse point, project into the finer
source and check that it is inside the full-weight interior, a valid fine sample
covers its sampling cell, and their camera-space depths agree within
`REPLACEMENT_DEPTH_TOLERANCE=0.01` (1%). Only then remove it from the exported
point cloud. Unsupported cells, depth discontinuities, clearly different surfaces
and the feather band retain their existing points. New samples are inserted at
the same long-derived surface positions.

The border band keeps the existing RGB smoothstep blending; new close points
blend into the already-composed mid color. Ordinary XYZRGB PLY has no alpha field;
this version bakes blended RGB rather than accumulating transparent point layers.

Center removal alone cannot stop a large coarse disk outside the region from
reaching inward. The GPU renderer therefore retains nearest-depth buffers per
source. In a finer source's interior, the finer covered surface wins only when
its depth is within 1% of the globally nearest surface. Its own nearest depth
still wins within that source. A genuinely closer foreground surface remains
visible; if no finer footprint covers the pixel, ordinary nearest-Z fallback
remains available. The feather band also uses nearest-Z and the preblended RGB.

The ordinary PLY itself contains fewer coarse points. `point_source_ids.npy`
records retained point provenance (0=long, 1=mid, 2=close), aligned with
`long_mid_close.ply` and `point_world_radii.npy`. Stats include per-stage
`removed_*_coarse_points`, `retained_by_source`, native input dimensions and the
replacement tolerance. `*_points` counts added candidates; total count now equals
original long points + added mid/close points - removed coarse points.

The original long-only cloud and the intermediate long+mid cloud remain separate
for comparison. No additional geometry prediction or 3DGS optimization is added.
