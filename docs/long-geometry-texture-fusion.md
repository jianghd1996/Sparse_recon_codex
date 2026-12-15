# Single-long geometry and three-lens texture fusion

This experiment is enabled directly on `experiment/three-lens-trajectories`.
Keep the existing run entry point, exactly `long.jpg`, `mid.jpg`, `close.jpg`
in the input image directory, and enable `run_DA3` to regenerate geometry and
camera metadata. Old cached DA3 results do not exercise the new path.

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
   scales, rotations, opacities and Gaussian count unchanged. The same fused
   colors initialize the COLMAP point cloud.
6. Render the same five 81-frame trajectories with the three calibrated
   cameras. COLMAP contains three original image cameras plus 405 planned
   cameras, but only one long-derived geometry grid. Pixel-space intrinsics are
   consistently scaled for processing, rendering and reconstruction export.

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
undistortion, exposure matching, extra Gaussian densification or geometry
optimization. Recoloring a fixed low-resolution Gaussian grid cannot recover
missing geometric structures or all the additional telephoto detail.

## Validation

```bash
python -m unittest discover -s tests -p test_long_geometry.py -v
python -m unittest discover -s tests -p test_named_lens_trajectories.py -v
```

CPU tests cover known homography / camera recovery, actual SIFT zoom matching,
matching failures, visibility and blending, preservation of geometry, single-image
DA3 invocation, metric-scale handling and COLMAP camera / color export. CUDA DA3,
gsplat rasterization and end-to-end video / reconstruction require a server run.
