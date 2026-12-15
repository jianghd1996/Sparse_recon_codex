> Current entry point uses the new **depth-only XYZRGB point-cloud** experiment.
> See [depth-pointcloud.md](depth-pointcloud.md). The Gaussian description below
> is retained as historical reference and is not the current inference path.

# Three-lens trajectory experiment

Current default: **long.jpg-only DA3 geometry plus mid/close projected
texture fusion, exported directly as `3dgs_render/da3_fused.ply`**.
3DGS optimization is disabled by default; enable `run_3dgs_iter` to optimize
from the three original images afterward. Video generation
and trajectory rendering are disabled; the trajectory description below applies
only if explicitly re-enabling `run_gen_video=true`. See [long-geometry-texture-fusion.md](long-geometry-texture-fusion.md)
for matching assumptions, diagnostics and tuning constants.

Branch: `experiment/three-lens-trajectories`, based on
`experiment/video-dit-batch2` at `c37eeb927e33be064d767b5099c3ea9c6b526272`.

Use exactly `image/long.jpg`, `image/mid.jpg`, and `image/close.jpg`.
Names identify the cameras; neither filename sorting nor estimated yaw determines
their semantic order. Keep the existing run entry point and `view_num: 81`.

| Segment | Start | End | Motion |
| --- | --- | --- | --- |
| 0 | long | mid | Camera-center translation, rotation SLERP, linear intrinsics |
| 1 | mid | close | Camera-center translation, rotation SLERP, linear intrinsics |
| 2 | long | long | Closed local spherical wobble |
| 3 | mid | mid | Closed local spherical wobble |
| 4 | close | close | Closed local spherical wobble |

There are 405 planned frames at 81 frames per segment. All segment endpoints
use the exact input poses and intrinsics. Existing video conditioning uses the
corresponding inputs at both ends and the endpoint input as the reference image.
Each wobble keeps its lens intrinsics constant and faces a local point in front
of that camera. Motion tapers smoothly at the endpoints. Angular caps are
6 degrees horizontally and 4 degrees vertically, reduced further for narrow
fields of view (normalized image-motion limits: 0.12 horizontal / 0.08 vertical).
Both angular and image-motion limits are approximately twice the initial version.
The actual peak motion is smaller because of the smooth envelope.

The local focus distance comes from a deterministic sample of up to 4096
Gaussian world positions, preferring the central image region. Coincident
cameras with different focal lengths therefore work without solving for a
shared sphere center; the first two segments become zoom transitions if their
estimated poses coincide.

This experimental planner deliberately replaces the old upper/lower,
extrapolation and crop trajectory generation, even if the existing run options
enable those paths. It always returns exactly five segments. The current geometry source and
texture-fusion path are described in the linked document above. Video-generation
and reconstruction settings retain their base-branch behavior. In particular,
the existing position-based reconstruction sampler is unchanged; this change
does not add focal-length-aware sampling.

CPU geometry / export compatibility checks:

```bash
python -m unittest discover -s tests -p test_named_lens_trajectories.py
```

