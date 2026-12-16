# Phase-aligned three-video spiral zoom blending

Run:

```bash
python run_test_video_spiral_blend.py
```

The batch entry defaults to:

```python
work_dir = '/mnt/DataPart/PrivateSpace/jianghongda/data/00_1216_sharp_blending/'
run_list = []  # all cases; use ['car'] for one case
skip_list = []
```

Each case contains `long.mp4`, `mid.mp4`, and `close.mp4` directly. Here `long`
means the wide view, `mid` the middle focal length, and `close` the telephoto view.
Original video files are never modified.

## Motion and phase

The three source videos are assumed to have matching motion phases/directions.
A shared normalized phase 0..1 selects frames from each video, so different FPS
or frame counts are accommodated without automatic phase-offset estimation.

- First segment: one forward source-video cycle while zooming long -> mid -> close.
- Second segment: another forward source-video cycle while zooming close -> mid -> long.
- Source playback is never reversed. Only zoom progress reverses in the second segment.
- The source videos must return to approximately the starting view for a visually
  continuous loop at the segment join. Input motion includes any opening rise and
  final return already present in the videos. The code does not invent camera height.

The spiral effect is orbiting motion from the videos combined with gradual image
zoom, not a newly reconstructed 3D helix. A half-cosine zoom schedule eases the
zoom velocity to zero at the close endpoint before zooming back out. The two zoom
legs share that endpoint, while source orbital phase keeps progressing.

## Alignment and image blending

1. Estimate mid -> long and close -> mid homographies from same-phase frames.
   Prefer composing them for close -> long; use direct close -> long matching as
   a fallback. No prior camera statistics, DA3, neural models, or GPU are required.
2. Use mutual SIFT + RANSAC at keyframes. Center-crop retries handle wide/tele
   scale differences. Track feature correspondences in both videos between
   keyframes with forward/backward Lucas-Kanade checks.
3. Interpolate the wide/mid/close view footprints in the long frame. Interpolate
   footprint center and log size to obtain the current output field of view.
4. Warp native frames into that field and composite long -> mid -> close in linear
   RGB using premultiplied, feathered masks. Mip downsampling reduces aliasing.
   Exposure and color adjustment remain off.

A mapping may be held for up to three failed phases; after that the corresponding
image layer is disabled rather than using a fabricated alignment. The latest
valid geometry still defines the zoom field, while wider layers fill the image.
Failure to obtain any close mapping at the first phase fails the case with a report.
The second cycle reuses the first cycle's phase-specific transforms to avoid
independent alignment jitter between the zoom-in and zoom-out legs.

This is a global 2D alignment baseline. Independently generated SHARP videos can
have different local geometry/parallax, which a single homography cannot fully
remove. Alignment quality and seam artifacts must be inspected on the actual
server videos; phase alignment alone does not guarantee spatial correspondence.

## Configuration

- `fps: null`: use long.mp4 FPS.
- `frames_per_segment: null`: preserve long.mp4 duration at the output FPS.
- `feather_fraction: 0.08`: source-frame boundary transition width.
- `match_interval: 8`: SIFT keyframe interval (LK tracking between keyframes).
- `match_max_side: 960`: largest dimension for matching/tracking images.
- `max_hold_frames: 3`: maximum duration for reusing a failed alignment.

The fixed output canvas preserves long's aspect ratio and is capped at 1080p and
all input native sizes. MP4 requires even dimensions; odd dimensions are padded
by one pixel without changing the rendering geometry. Output videos have no audio.

## Outputs per case

Inside `<case>/spiral_blending/`:

- `spiral_long_to_close.mp4`: forward orbit plus zoom-in.
- `spiral_close_to_long.mp4`: forward orbit plus zoom-out.
- `spiral_roundtrip.mp4`: concatenation of both legs.
- `preview/in_*.png`, `out_*.png`: lossless start/middle/end preview images.
- `preview/*_weights.png`: long/mid/close effective contributions in R/G/B.
- `alignment.json`: per-phase matrices, match quality, holding/fallback information.
- `timeline.json`: output frame, segment, source phase/frame indices, zoom progress,
  field-of-view quad, and coverage. Unwrapped phase increases across both legs.
- `run_report.json`: status, video metadata, missing alignment counts, total time.

All outputs use fixed paths and are overwritten on a rerun. Existing static-photo
alpha blending, DA3/point-cloud pipelines, and original source videos are retained.
