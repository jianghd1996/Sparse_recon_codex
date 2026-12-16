# Original-photo zoom with lens orbit inserts

Run `python run_test_photo_zoom_inserts.py` on the same branch. Existing video
experiments and outputs are untouched. This entry writes only
`<photo case>/photo_zoom_inserts/photo_zoom_with_orbits.mp4` and `run_report.json`.

Order: long.mp4 -> original-photo long-to-mid zoom -> mid.mp4 -> original-photo
mid-to-close zoom -> close.mp4. No reverse leg and no cross-lens video-frame
matching or video warping. Clip frames retain original FOV, resized to the common
canvas with letterboxing if necessary. Video FPS is resampled; audio is omitted.

Entry defaults:

- `work_dir=/mnt/DataPart/PrivateSpace/jianghongda/data/00_1209_long_mid_short/`
- `video_root=/mnt/DataPart/PrivateSpace/jianghongda/data/00_1216_sharp_blending/`
- Each root contains matching case directories; clips are directly named
  long.mp4, mid.mp4, close.mp4. `run_list=[]` processes every photo case.
- Photos are long.jpg, mid.jpg, close.jpg; image directory discovery reuses the
  existing recorded/image_icc/image_three_lens/image policy.
- Each photo zoom is 4 seconds; output FPS 24; canvas capped at the native size
  of all inputs and 1080p, preserving aspect ratios; odd output sizes are padded.
- Clip starts/ends blend to their corresponding original photo over 0.25 seconds
  (bounded for very short clips); set `join_seconds=0` to preserve clip pixels
  without these joins. Clips must return near their original viewpoints; a
  large endpoint mismatch can still ghost during this short join.
- Static photo composition defaults to GPU 6 (logical cuda:0); matching, video
  decoding, fitting and MP4 encoding use CPU. Set blend_device=cpu for CPU only.

Source calibration reuses depth_pointcloud/pointcloud_stats.json or
alpha_reconstruction/source_cameras.json if present; otherwise adjacent original
photos are matched once with SIFT. DA3/reconstruction is never run here. Original
photo transitions use premultiplied linear-light alpha composition, edge feather,
and quintic eased center/scale interpolation. First/last zoom frames explicitly
use the corresponding original photo, matching the orbit anchors. The report
records segment frame ranges and calibration source for inspection.
