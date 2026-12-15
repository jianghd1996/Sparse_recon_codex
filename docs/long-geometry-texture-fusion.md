> Current entry point uses the new **depth-only XYZRGB point-cloud** experiment.
> See [depth-pointcloud.md](depth-pointcloud.md). The Gaussian description below
> is retained as historical reference and is not the current inference path.

# Single-long geometry and lens texture fusion

## Current temporary mode: long + mid only

The entry point currently stages only `long.jpg` and `mid.jpg` into
`<case>/image_long_mid/`. `close.jpg` may stay in the original image folder but
is excluded from preprocessing, matching, texture fusion, densification and
rendering. A folder containing only long/mid is also supported. DA3 still sees
only long. No diffusion or 3DGS optimization is enabled by default.

Current outputs:

- `3dgs_render/da3_fused.ply`: long geometry with mid texture and local densification.
- `3dgs_render/fused_preview_long_mid/`: long/mid renders and comparisons.
- `3dgs_render/fused_long_to_mid.mp4`: pure Gaussian long-to-mid zoom.
- `geometry_recon_long_mid/`: isolated COLMAP / optional reconstruction inputs.

Previous close preview files / videos may remain in their old folders; the new
preview folder and video name distinguish this test. The rest of this document
describes the general three-lens implementation retained for reference.


This experiment is enabled directly on `experiment/three-lens-trajectories`.
The run entry point now defaults to **unoptimized fused Gaussian preview**:
`run_DA3=true`, `run_3dgs_iter=false`, `run_gen_video=false`, `run_livephoto=false`.
The complete Gaussian result is saved to `<case>/3dgs_render/da3_fused.ply`
immediately after projection-color fusion, before any optional optimization.
Set `run_3dgs_iter=true` only when additionally testing 3DGS optimization. Put exactly
`long.jpg`, `mid.jpg`, `close.jpg` in the input image directory. No diffusion
video model, trajectory planning or trajectory rasterization runs in this mode.
Enable `run_DA3` to regenerate geometry and camera metadata; old cached DA3
results do not exercise the new path.

## Flow

1. DA3 sees **only long.jpg**, with Gaussian prediction enabled and automatic
   export disabled. It produces one processed image / depth / confidence grid
   and one set of Gaussians.
2. Mutual SIFT matches and RANSAC estimate long-to-mid and long-to-close image
   homographies. No additional learned model or dependency is introduced;
   OpenCV needs `SIFT_create` (OpenCV 4.4+).
3. With the predicted long intrinsic matrix, RQ decomposition initializes each
   other camera, followed by robust zero-skew pinhole fitting on matched points:
   `H = K_target R_relative inv(K_long)`. All optical centers are fixed equal.
   RQ skew is recorded for diagnostics; acceptance is based on median / 95th
   percentile reprojection errors of the constrained fit. Small relative
   rotations and principal-point offsets are supported. There is
   no triangulation or independent mid/close depth inference.
4. Project existing Gaussian centers into the original input images. Prefer the
   source with greater focal length in pixel units, retain long texture outside
   the narrower fields, and feather the narrower image borders. Behind-camera,
   out-of-frame and reference-ray-occluded samples are excluded.
5. Update color SH coefficients (DC only in fused regions), keeping means,
   scales, rotations, opacities and Gaussian count unchanged in the coarse grid.
   The subsequent local densification stage creates a separate Gaussian scene
   for PLY and preview rendering, as described below. The same fused
   colors initialize the COLMAP point cloud.
6. Save the full unoptimized Gaussian PLY, including world positions, all SH
   coefficients (DC and higher bands), scales, wxyz rotations and opacity. The
   binary little-endian 3DGS layout stores log-scales and opacity logits. Only
   exact opacity endpoints are clamped to finite logits; there is no Gaussian
   pruning, recentering, scene rescaling, opacity boost or optimization. Export
   is chunked and replaces the PLY only after successful writing.
7. Export only the three calibrated input cameras and the fused point cloud.
   When optimization is enabled, copy the three true inputs into
   `geometry_recon/image`, with COLMAP under
   `geometry_recon/sparse/0`. Optimize 3DGS using exactly these three images,
   without generated frames or additional sampling. This directory is separate
   from previous `gen_video` caches. Pixel-space intrinsics remain consistently
   scaled for processing and reconstruction export.

The Gaussian PLY is independent of `geometry_recon/sparse/0/points3D.ply`,
which is only a colored point cloud for reconstruction initialization. Re-running
DA3 overwrites `da3_fused.ply` with the latest fused result.

The former five 81-frame trajectories remain available only when explicitly
re-enabling `run_gen_video=true`; that mode retains the old `gen_video` directory.
`debug=true` alone does not enable trajectory rendering in geometry-only mode.
Crop enhancement and LivePhoto model loading are skipped without video generation.

The Gaussian renderer now honors calibrated principal points and uses fx/fy
directly; forcing every camera's principal point to the image center would
otherwise break the registered texture alignment.

## Local tuning / diagnostics

Tune constants near the top of
`DA3/src/depth_anything_3/utils/long_geometry.py`:

| Constant | Default | Meaning |
| --- | --- | --- |
| MATCH_MAX_SIDE | 1600 | Longest matching image side; color sampling stays full resolution |
| SIFT_FEATURES | 12000 | Feature cap per image |
| RATIO_TEST | 0.75 | Descriptor ratio filter |
| MIN_INLIERS | 20 | Minimum RANSAC inlier matches |
| MIN_INLIER_RATIO | 0.35 | Required inlier fraction |
| RANSAC_PIXELS | 3.0 | RANSAC threshold in resized target pixels |
| MAX_MEDIAN_ERROR | 4.0 | Accepted fitted-camera median error in resized target pixels |
| MAX_P95_ERROR | 12.0 | Accepted fitted-camera 95th percentile error in resized target pixels |
| FEATHER_FRACTION | 0.08 | Border blending width relative to the smaller image dimension |

`long_geometry_alignment.json` is saved under the existing DA3 render output
directory, beside the trajectory metadata. It records matches, inliers,
reprojection errors, fitted homographies / cameras and fused-point coverage.
The main log prints a summary. Failed alignment also writes this JSON with
status=failed, failed_image and failed_match diagnostics (including the fitted
errors and initial skew when available). Skew alone no longer rejects the fit.
A large residual still raises an error. Failed matches raise a descriptive error rather
than falling back to a three-image geometry inference.

Assumptions: the scene is static, the images share an optical center, and lens
distortion is small or already corrected. This version does not do lens
undistortion, exposure matching or geometry optimization. Local surface
densification increases texture sampling but does not estimate new geometry. Recoloring a fixed low-resolution Gaussian grid cannot recover
missing geometric structures or all the additional telephoto detail.

## Validation

```bash
python -m unittest discover -s tests -p test_geometry_only_pipeline.py -v
python -m unittest discover -s tests -p test_long_geometry.py -v
python -m unittest discover -s tests -p test_named_lens_trajectories.py -v
```

CPU tests cover known homography / camera recovery, actual SIFT zoom matching,
matching failures, visibility and blending, preservation of geometry, single-image
DA3 invocation, metric-scale handling and COLMAP camera / color export. CUDA DA3,
gsplat rasterization and end-to-end video / reconstruction require a server run.


## Three-camera still previews

Each run also renders the original DA3 colors and the fused colors using all
Gaussians at the calibrated long/mid/close cameras. These are still PNGs at the
DA3 processed resolution, not diffusion outputs. A separate pure Gaussian
long-to-close zoom video is also written, as described below. Rendering
uses raw opacity (with only the same finite-endpoint clamp as the PLY), all SH
bands and the calibrated principal points. It does not apply the legacy
renderer's bottom-opacity pruning or 5x opacity boost. The DA3 model is offloaded
before still rendering to leave GPU memory for gsplat.

Files under `<case>/3dgs_render/fused_preview/`:

- `long.png`, `mid.png`, `close.png`: fused Gaussian renders.
- `*_before.png`: same geometry and camera, before color projection.
- `*_alpha.png`: accumulated opacity; dark areas indicate low Gaussian coverage.
- `*_compare.png`: left=input, middle=before fusion, right=after fusion.
- `preview_stats.json`: total point counts before/after, projected centers in each
  camera frustum, opacity distribution and alpha coverage/differences. Point counts and alpha can now differ because
  the after scene includes local densification and coarse-point fading.

The preview rasterizer preserves the data written to `da3_fused.ply`; the COLMAP
`points3D.ply` is still only an initialization point cloud. A visually missing
region cannot be diagnosed from point count alone: compare before/after images
and alpha to distinguish original geometry/opacity issues from color mapping.


## Local mid/close surface densification (enabled by default)

`lens_densify.py` adds samples without running another depth model:

1. Build the long camera-space depth surface from the original Gaussian grid.
2. Map a regular grid of mid/close image pixel rays into that grid using the
   calibrated same-center homography. Work in world coordinates with metric
   scaling applied once.
3. Bilinearly interpolate depth only in finite, positive 2x2 cells with positive
   source opacity. Skip cells with more than 5% relative depth variation, so no
   samples bridge foreground and background.
4. Back-project samples to the long surface. Copy the local source rotation,
   reduce Gaussian scales according to the sampling footprint, and sample the
   corresponding high-resolution source image color into DC SH.
5. Fade earlier coarse/mid opacities in areas actually covered by valid new
   samples. Use optical-thickness weights and border feathering rather than
   retaining full-opacity duplicates. Depth discontinuities and unsupported
   areas retain their coarse points.

Tune constants at the top of `DA3/src/depth_anything_3/utils/lens_densify.py`:

- `MAX_NEW_PER_LENS=400000`, `MAX_NEW_TOTAL=800000`: conservative sampling caps.
- `MAX_RELATIVE_DEPTH_JUMP=0.05`: depth-edge rejection threshold.
- `MAX_CHILD_SCALE_RATIO=0.9`: require finer samples than the original grid.

`da3_fused.ply` and all previews use the densified scene. `densification.json`
records actual point growth, sampling steps and rejected depth-edge candidates.
The original one-view grid remains intact for COLMAP initialization / optional
3DGS optimization. This is resampling of existing geometry; it does not recover
missing long-image geometry or automatically correct cross-photo exposure.

## Long-to-close Gaussian zoom video

`<case>/3dgs_render/fused_long_to_close.mp4` renders the densified scene from the
long camera to the close camera, interpolating poses, focal lengths and principal
points. Default length is the run's `view_num` (81 frames), at 24 FPS. No diffusion
model or 3DGS optimization is used. Frames stream directly to MP4, so GPU / host
memory does not grow with video length. The camera path is saved alongside as
`fused_long_to_close.json`. The first and last frames use the corresponding exact
original camera calibrations; odd image sizes are padded rather than stretched.
