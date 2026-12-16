# Updated transition and alignment experiment

The current batch entry uses quintic easing for each long->mid and mid->close
camera interval: velocity and acceleration approach zero at the mid waypoint,
avoiding the speed/direction discontinuity of the previous piecewise interpolation.
The source-video phase still advances normally; only virtual zoom is eased.

Coverage blending now starts at 20% and reaches full target opacity at 95%,
increasing the crossfade window. `zoom_alpha_max_step=0.04` additionally limits
each layer opacity change per output frame, including across the two segments.
Very short segments may not reach full opacity; this avoids forcing an endpoint
jump. Geometry loss can still disable a layer immediately.

The batch reduces spatial-warp smoothing sigma to 1.0 for both lenses and disables
the previous footprint-speed cap (`alignment_max_step=0.0`). That cap was repeatedly
saturating on close and can accumulate registration lag. Local residual EMA alpha
is 0.65 and its step cap is 4 work pixels, allowing current-frame correction to
follow rather than keeping stale offsets. Outlier rejection/interpolation remain.
These are new experimental defaults; faster response can allow more match jitter.

With `close_refine_composite=true`, local close registration uses a low-resolution
render of the current long+mid composition in close's coordinate frame, including
mid's residual correction and current alpha. It excludes close itself to avoid
feedback. Mid still registers against long. This extra render costs processing
and a GPU-to-CPU copy for optical flow. Global close SIFT remains close-to-mid
similarity. Console `adj=` is the maximum corner adjustment between the estimated
and rendered global warp, in native long pixels. Large values indicate that low
raw SIFT reprojection error may not describe the rendered placement.

These changes do not guarantee correspondence for independently generated videos
with different geometry/occlusion/content; zoom itself adds no matching evidence.
Use the alignment overlap previews and JSONL to inspect residual disagreement.
Earlier sections below describe previous defaults for comparison.

---

# Current test: viewport-adaptive spiral lens blending

The batch entry defaults to `enable_zoom=true`, `zoom_adaptive_blend=true`,
`zoom_blend_start_coverage=0.5`, and `zoom_blend_full_coverage=0.9`.
It plays one forward orbit while zooming long -> mid -> close, then another
forward orbit while zooming close -> mid -> long. Outputs are the previous
`spiral_long_to_close.mp4`, `spiral_close_to_long.mp4`, and `spiral_roundtrip.mp4`.

For each lens, compute the intersection of its full stabilized projected footprint
with the current zoom viewport, divided by the viewport area (in long coordinates).
Below 50% overlap its contribution is zero, from 50% to 90% it increases via
smoothstep, and at 90% it reaches full layer opacity, subject to a short ease-in
at the start of its zoom stage. Mid begins in the first half of zoom; close
cannot enter before the mid waypoint. The same rule reverses naturally on zoom-out.
Layer alpha multiplies the spatial feather/trim mask before premultiplication,
so uncovered detail boundaries still reveal wider lenses and long is always the
base layer. Both CPU and GPU use this logic. At the join between the two segments
trim does not reset; the initial eight-frame trim ramp runs only once.

The console `a=` field reports each lens's global opacity (0..1). The timeline
and per-frame JSONL store `layer_opacities` and `viewport_coverages`. This is a
**rendering gate**, not an increase in available matching features: the existing
per-phase SIFT, close-to-mid similarity, smoothing and residual flow are retained.
Large misalignment can still be visible near a focal transition. A missing
transform disables that lens as before. Set `zoom_adaptive_blend=false` to compare
with the previous always-on spiral blend, or `enable_zoom=false` to compare with
fixed-long replacement. GPU 6 remains the default for composition.

---

# Optional test: fixed long-video view

Set `"enable_zoom": false` to test fixed-long replacement with
`"detail_border_trim": 0.08`. It plays the long video once at its original field
of view, spatially matches each phase's mid/close videos, and replaces their
corresponding regions (long -> mid -> close). No virtual zoom/crop is applied.
Output: `<case>/spiral_blending/long_replaced.mp4`. Resolution follows long's
aspect/native size, capped at 1080p without upscaling (odd sizes padded for MP4).
First/middle/last previews include `long_*_compare.png`: input long on the left,
replacement on the right. Source files remain untouched.

Generated detail-video borders may be blurry. Gradually trim each side of
mid/close by `detail_border_trim` times that axis's dimension, then feather
**inside** the retained region. Frame zero uses the full detail footprint with
the normal border feather. `border_trim_transition_frames=8` uses smoothstep
from zero trim at frame 0 to the full trim at frame 8. Set it to zero for the
old abrupt switch. The same blender and GPU grids are reused; only masks change
during the transition. Long stays a full-canvas background;
its blurry outer border cannot be recovered from narrower views. Trim is a fixed
exclusion band, not an automatic blur detector; adjust it to the case (`0` disables).
Matching/local-flow estimation still sees the original frames; trimming controls
which source pixels enter composition. Close opacity priority remains unchanged
inside its retained region. Trimmed areas reveal mid/long underneath.

GPU 6 remains the batch default for compositing; matching and flow remain CPU.
The entry now defaults to the two-leg coverage-adaptive spiral zoom described below.
Settings/report/timeline files use the same output directory as before and are
overwritten; previously generated spiral videos are left intact for comparison.

---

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
   a fallback. No prior camera statistics, DA3, or learned models are required. The entry defaults
   to GPU composition; an explicit CPU mode is also available.
2. By default, use fresh mutual SIFT + RANSAC at **every phase**, with center-crop
   retries for wide/tele scale differences. LK tracking is a fallback; increasing
   `match_interval` above 1 trades speed for less frequent fresh matching. Failed
   transforms are held for at most one frame by default.
3. Estimate the complete cycle before rendering. Temporally smooth only the
   planned lens footprints, then interpolate center/log size for the output field
   of view. **Raw per-frame homographies still align the image pixels**; they are
   not replaced by smoothed transforms that would reintroduce spatial misalignment.
4. Warp native frames into that field and composite long -> mid -> close in linear
   RGB using premultiplied, feathered masks. Mip downsampling reduces aliasing.
   Exposure and color adjustment remain off.
5. Correct local residual misalignment after the homography. Warp the wide frame
   into each detail view and estimate forward/backward DIS flow (Farneback if DIS
   is unavailable). Sample original detail pixels through the residual mapping.
   Reject large/inconsistent residuals. Flow confidence controls only displacement:
   low confidence returns to the **same detail frame's global-homography sample**,
   rather than revealing mid/long. Detail opacity uses geometric coverage and its
   feathered boundary only, so close's covered interior stays close-owned.
   This handles small local geometry/position fluctuations without changing phase.

A mapping may be held for up to one failed phase; after that the corresponding
image layer is disabled rather than using a fabricated alignment. The latest
valid geometry still defines the zoom field, while wider layers fill the image.
Failure to obtain any close mapping at the first phase fails the case with a report.
The second cycle reuses the first cycle's phase-specific transforms to avoid
independent alignment jitter between the zoom-in and zoom-out legs.

This combines global and local 2D alignment. Independently generated SHARP videos
can still disagree at large occlusions, changing geometry, or missing content;
flow cannot guarantee correction of these cases. Inspect the actual server
videos and reliability previews. Phase alignment alone is not spatial alignment.

## Configuration

- `fps: null`: use long.mp4 FPS.
- `frames_per_segment: null`: preserve long.mp4 duration at the output FPS.
- `feather_fraction: 0.08`: source-frame boundary transition width.
- `match_interval: 1`: fresh SIFT interval; 1 matches every frame, larger values use LK between keyframes.
- `match_max_side: 960`: largest dimension for matching/tracking images.
- `max_hold_frames: 1`: maximum duration for reusing a failed alignment.
- `local_alignment: true`: enable dense residual flow and reliability masks.
- `flow_max_side: 640`: residual flow working resolution, preserving aspect ratio.
- `flow_fb_threshold: 1.5`: forward/backward consistency threshold in working pixels.
- `flow_max_shift: 24.0`: maximum residual displacement in working pixels.
- `trajectory_smoothing: 2.0`: Gaussian sigma in phase frames for planned footprints;
  0 disables framing smoothing. It never smooths away pixel-alignment corrections.
- `blend_device: "cuda:0"` in the batch entry: PyTorch GPU composition.
  Set `"cpu"` to use the previous OpenCV composition path.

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
- `preview/align_mid_*.png`, `align_close_*.png`: wide projected into detail view,
  original detail, global overlap, local-corrected overlap, flow reliability.
- `alignment.json`: per-phase matrices, reprojection errors, holding/fallback
  information, and raw/smoothed view footprints.
- `timeline.json`: output frame, segment, source phase/frame indices, zoom progress,
  field-of-view quad, coverage, and local-flow quality. Unwrapped phase increases across both legs.
- `run_report.json`: status, video metadata, missing alignment counts, CPU alignment/flow time, composition/encoding time, total time.

All outputs use fixed paths and are overwritten on a rerun. Existing static-photo
alpha blending, DA3/point-cloud pipelines, and original source videos are retained.

## GPU 6 composition

The batch entry defaults to physical GPU 6 before importing torch, and respects
an explicit shell mask. To ensure the requested card is used:

```bash
CUDA_VISIBLE_DEVICES=6 python run_test_video_spiral_blend.py
```

`cuda:0` is the logical index within that visible set. There is no NCCL or
multi-GPU communication. SIFT, LK, residual DIS flow, video decoding, and MP4
encoding remain on CPU; remapping, linear-color conversion, mip filtering and
alpha composition run on the GPU. Only output RGB is read back each video frame;
weights are downloaded for the sparse diagnostic PNGs only. Expect extra CPU
work from per-frame matching and bidirectional local flow. GPU acceleration does
not remove those costs.

For comparisons, set `local_alignment=false` to disable local flow,
`trajectory_smoothing=0` to disable framing smoothing, or `blend_device="cpu"` to
select the original OpenCV renderer. The Python helper defaults to CPU for
backward compatibility; the user-facing batch entry enables GPU 6 by default.

## Close-region ownership

Local-flow confidence is not a transparency mask. It attenuates the residual
sampling offset; confidence zero uses the original global homography for that
same lens. Thus confidence fluctuations cannot switch a valid close interior
back to mid/long. The same rule is used by both OpenCV and GPU renderers. Only
actual out-of-frame pixels, a missing global alignment, and the intended source
border transition can reveal the wider layers. Flow diagnostic images show
sampling-correction confidence, while `*_weights.png` shows actual lens weights.
The report records these separately as `local_confidence_policy` and
`detail_alpha_policy`. This corrects cross-lens flashing; it does not by itself
eliminate all temporal variation in the estimated displacements.


## Temporal stability of the actual replacement regions

`alignment_smoothing=1.5` now smooths **source-to-long warps**, rather than only
the optional zoom framing. It operates on each detail image's projected four
corners and refits a homography; matrix coefficients are not averaged.

- A five-frame temporal median detects corner outliers exceeding
  `alignment_outlier_threshold=0.08` times the lens footprint diagonal.
- Interior missing/rejected runs up to `alignment_max_gap=3` frames are
  interpolated. Longer failures stay unavailable rather than freezing an old
  match indefinitely.
- Gaussian smoothing uses sigma `alignment_smoothing` in output frames. Each
  contiguous run's first valid frame is anchored, including the trusted first
  video frame.
- `alignment_max_step=0.025` caps the largest corner displacement per output
  frame to 2.5% of the **previous detail footprint diagonal**, in long coordinates.
  This bounds translation, scale and projective corner motion together.
- Local residuals use EMA `local_temporal_alpha=0.35` and a per-frame vector-change
  cap `local_temporal_max_step=1.5` in flow-work pixels. Confidence is applied
  before filtering the effective offset; it never gates layer opacity. Filters
  reset between playback cycles and after missing global matches.

`alignment.json` keeps both `raw_detail_to_long` and the rendered `detail_to_long`,
plus per-frame rejection/interpolation status and corner adjustment. `timeline.json`
includes temporal/local settings and diagnostics. Raw matching quality fields
still describe the original estimator, not a new reprojection score after filtering.

This prior trades some exact per-frame registration for continuity, assuming small
inter-frame viewpoint changes. Fast real motion can lag under a tight step cap;
raise `alignment_max_step` / `local_temporal_alpha` or lower the smoothing sigma
if needed. It cannot fix incorrect but consistently wrong matches. Set smoothing,
step cap, outlier threshold and max gap to zero, and local alpha to 1 with local
step cap zero, to recover independent frame alignment. Existing `trajectory_smoothing`
continues to affect only the optional zoom framing, not the fixed-long canvas.


## Per-frame matching logs

The batch entry sets `print_frame_matches=true`. Every rendered frame prints one
compact `[Match]` summary line and always flushes the complete JSON record
to `<case>/spiral_blending/match_frames.jsonl`. Set the flag false to silence
console lines while keeping the file. Capture the entire console with:

```bash
python -u run_test_video_spiral_blend.py 2>&1 | tee video_blend_debug.log
```

Each record contains zero-based output/source frames, phase, case, direct vs
via-mid close matching route, each pair's method/inliers/matches/median and p95
reprojection errors (in the matching base's resized pixels), raw/stabilized
footprint center/bounds/area and maximum corner movement (native long pixels),
temporal rejection/interpolation/adjustment, local flow reliability/shift/error
and filter settings. Unavailable measurements are null, not zero. Close via-mid
also includes the mid-to-long pair quality: its displayed pair reprojection error
is close-to-mid and is **not** an end-to-end close-to-long error.

Send `match_frames.jsonl` for quick analysis, preferably together with
`alignment.json` and `timeline.json` for matrices and render settings. The JSONL
is flushed frame by frame so a partially completed render is still diagnosable.

Console summary fields: `n=inliers/matches`, `err=median reprojection error` in
matching-base pixels, `step=raw->stabilized maximum corner displacement` in native
long pixels. First-frame/missing measurements display `-`. Abnormal temporal
status and a short failure reason appear when relevant. Close's `via_mid` error
is measured in the resized mid image; it is not directly comparable to mid's error.
The JSONL still retains centers/bounds, local flow metrics and full failure text.


## Constrained close matching

The default `close_alignment_model="similarity"` uses RANSAC partial affine
fitting (translation, rotation, uniform scale) for close-to-mid and its
close-to-long fallback. Mid-to-long still uses the original homography. The
close-to-mid transform is estimated in native pixel coordinates with shared
isotropic scaling; compose `H_mid_to_long @ S_close_to_mid` before applying
existing temporal stabilization and local residual flow. The final composed warp
can still be projective because mid-to-long is a homography. First-frame
anchoring, alpha ownership and border trimming are unchanged. Set
`close_alignment_model="homography"` for the previous experiment. Console close
status includes `/sim` or `/H`; full pair diagnostics record the model.


## Mid stability and first-frame transition

Mid retains its homography fitting and now uses independent defaults
`mid_alignment_smoothing=2.5` (previously 1.5) and `mid_local_temporal_alpha=0.2`
(previously 0.35). Close retains the prior settings. These moderate temporal
constraints reduce mid corner and residual-flow jitter but can increase lag
when the actual correspondence changes quickly. `timeline.json` and
`match_frames.jsonl` record the active per-frame trim.
