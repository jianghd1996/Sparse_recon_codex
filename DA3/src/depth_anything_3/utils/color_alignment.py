"""Match close exposure/white balance to long without changing native pixels' geometry."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MAX_WORK_SIDE = 1600
MAX_SAMPLES = 40000
MIN_SAMPLES = 256


def to_linear(rgb):
    x = np.asarray(rgb, dtype=np.float32) / 255.
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def to_srgb(x):
    x = np.clip(x, 0., 1.)
    x = np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)
    return np.rint(x * 255).clip(0, 255).astype(np.uint8)


def fit_color(source, reference):
    """Robust diagonal affine fit in linear RGB; no cross-channel color mixing."""
    source, reference = np.asarray(source), np.asarray(reference)
    good = (np.isfinite(source).all(1) & np.isfinite(reference).all(1)
            & (source > .005).all(1) & (source < .95).all(1)
            & (reference > .005).all(1) & (reference < .95).all(1))
    x, y = source[good], reference[good]
    stats = dict(status="skipped", sample_count=len(x))
    if len(x) < MIN_SAMPLES:
        return None, None, dict(stats, reason="insufficient unclipped overlap")
    if np.min(np.std(x, axis=0)) < .01:
        return None, None, dict(stats, reason="insufficient color variation")
    gain, bias = np.ones(3), np.zeros(3)
    for c in range(3):
        xc, yc = x[:, c], y[:, c]
        g, b = float(np.median(yc / xc)), 0.
        for _ in range(10):
            residual = yc - (g * xc + b)
            scale = max(1.4826 * np.median(np.abs(residual - np.median(residual))), .002)
            weights = np.minimum(1., 1.5 * scale / np.maximum(np.abs(residual), 1e-8))
            mx, my = np.average(xc, weights=weights), np.average(yc, weights=weights)
            g = np.clip(np.sum(weights * (xc-mx) * (yc-my)) /
                        max(np.sum(weights * (xc-mx)**2), 1e-8), .25, 4.)
            b = np.clip(my-g*mx, -.1, .1)
        gain[c], bias[c] = g, b
    before = float(np.median(np.abs(x-y)))
    after = float(np.median(np.abs(x*gain+bias-y)))
    stats.update(gain=gain.tolist(), bias=bias.tolist(), error_before=before, error_after=after)
    if after >= before or before < .001:
        return None, None, dict(stats, reason="no useful photometric improvement")
    return gain, bias, dict(stats, status="applied")


def align_close_lighting(images, cameras, intrinsics, alignment, output_dir):
    """Use calibrated same-center homography and trusted matching footprint.

    Estimation uses blurred, reduced images; correction is applied at native size.
    Input images are never modified. Insufficient evidence leaves close unchanged.
    """
    long, close = images["long.jpg"], images["close.jpg"]
    names = list(images)
    li, ci = names.index("long.jpg"), names.index("close.jpg")
    homography = (intrinsics[li] @ cameras[li, :3, :3] @
                  cameras[ci, :3, :3].T @ np.linalg.inv(intrinsics[ci]))
    def working(image):
        h, w = image.shape[:2]
        scale = min(1., MAX_WORK_SIDE/max(h,w))
        size = (max(1,round(w*scale)), max(1,round(h*scale)))
        matrix = np.diag([size[0]/w, size[1]/h, 1.])
        rgb = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        linear = cv2.GaussianBlur(to_linear(rgb), (0,0), 3.)
        return linear, matrix
    reference, sl = working(long)
    source, sc = working(close)
    h, w = source.shape[:2]
    step = max(1, int(np.ceil(np.sqrt(h*w/MAX_SAMPLES))))
    y, x = np.mgrid[0:h:step, 0:w:step]
    uv = np.stack([x.ravel(),y.ravel()], axis=1).astype(np.float64)
    mapped = np.c_[uv, np.ones(len(uv))] @ (sl @ homography @ np.linalg.inv(sc)).T
    with np.errstate(divide="ignore", invalid="ignore"):
        mapped = mapped[:,:2]/mapped[:,2:]
    rh, rw = reference.shape[:2]
    valid = (np.isfinite(mapped).all(1) & (mapped[:,0] >= 0) & (mapped[:,0] < rw-1)
             & (mapped[:,1] >= 0) & (mapped[:,1] < rh-1))
    diag = alignment.get("close.jpg", {})
    hull_points = np.asarray(diag.get("target_inliers", []))
    if hull_points.ndim == 2 and len(hull_points) >= 3 and "target_match_scale" in diag:
        native = np.c_[hull_points, np.ones(len(hull_points))] @ np.linalg.inv(
            np.asarray(diag["target_match_scale"])).T
        projected = native @ sc.T
        hull = cv2.convexHull((projected[:,:2]/projected[:,2:]).astype(np.float32))
        mask = np.zeros((h,w), np.uint8)
        cv2.fillConvexPoly(mask, np.rint(hull).astype(np.int32), 1)
        valid &= mask[uv[:,1].astype(int),uv[:,0].astype(int)].astype(bool)
    uv, mapped = uv[valid], mapped[valid]
    samples = []
    for offset in range(0, len(mapped), 16000):
        chunk = mapped[offset:offset+16000].astype(np.float32)
        samples.append(cv2.remap(reference, chunk[:,0].reshape(-1,1),
                                  chunk[:,1].reshape(-1,1), cv2.INTER_LINEAR).reshape(-1,3))
    sampled = np.concatenate(samples) if samples else np.empty((0,3))
    gain, bias, stats = fit_color(source[uv[:,1].astype(int),uv[:,0].astype(int)], sampled)
    result = dict(images)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if gain is not None:
        corrected = np.empty_like(close)
        for row in range(0, len(close), 128):
            corrected[row:row+128] = to_srgb(to_linear(close[row:row+128])*gain+bias)
        result["close.jpg"] = corrected
        Image.fromarray(corrected).save(output_dir/"close_lighting_adjusted.png")
    else:
        # Avoid retaining an adjusted photo from an earlier successful run.
        (output_dir/"close_lighting_adjusted.png").unlink(missing_ok=True)
    stats.update(reference="long.jpg", target="close.jpg", color_space="linear RGB",
                 homography_close_to_long=homography.tolist())
    with open(output_dir/"lighting_alignment.json", "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)
    print(f"[Close lighting] {stats}", flush=True)
    return result, stats
