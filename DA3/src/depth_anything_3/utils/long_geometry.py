"""One long.jpg geometry, three same-optical-center cameras and fused texture.

Tunable experiment constants live here; no learned matcher or extra model needed.
Camera / homography coordinates below are full-resolution image pixel coordinates.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.linalg import rq
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

MATCH_MAX_SIDE = 1600
SIFT_FEATURES = 12000
CROP_MATCH_FACTORS = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
RATIO_TEST = 0.75
RANSAC_PIXELS = 3.0  # measured in the resized target matching image
MIN_INLIERS = 20
MIN_INLIER_RATIO = 0.35
MAX_MEDIAN_ERROR = 4.0  # same resized-target coordinates
MAX_P95_ERROR = 12.0
MAX_SKEW_RATIO = 0.02
FEATHER_FRACTION = 0.08
CHUNK_SIZE = 131072
SH_C0 = 0.28209479177387814


def select_lens_images(image_paths, active_names=("long.jpg", "mid.jpg")):
    """Select this experiment's inputs without requiring deletion of close.jpg."""
    by_name = {Path(path).name: path for path in image_paths}
    missing = set(active_names) - by_name.keys()
    if missing:
        raise ValueError(f"Missing active lens images: {sorted(missing)}")
    return [by_name[name] for name in sorted(active_names)]


def save_fused_gaussians(gaussians, output_path):
    """Write standard binary 3DGS PLY with all fused SH bands, without optimization.

    DA3 stores activated scales / opacities. PLY uses log-scales and opacity
    logits; positions and wxyz rotations remain in the original world frame.
    No confidence, opacity, depth or border pruning is applied.
    """
    count = gaussians.means.shape[1]
    if (gaussians.means.shape != (1, count, 3) or
            gaussians.scales.shape != (1, count, 3) or
            gaussians.rotations.shape != (1, count, 4) or
            gaussians.harmonics.shape[:3] != (1, count, 3) or
            gaussians.opacities.shape[:2] != (1, count) or
            np.prod(gaussians.opacities.shape[2:], dtype=int) != 1):
        raise ValueError("Expected one scene of 3D Gaussians with scalar opacity")
    bands = gaussians.harmonics.shape[-1]
    if bands < 1 or int(np.sqrt(bands)) ** 2 != bands:
        raise ValueError(f"Invalid SH coefficient count: {bands}")
    fields = ["x", "y", "z", "nx", "ny", "nz"]
    fields += [f"f_dc_{i}" for i in range(3)]
    fields += [f"f_rest_{i}" for i in range(3 * (bands - 1))]
    fields += ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    header = ["ply", "format binary_little_endian 1.0",
              "comment DA3 geometry with projected lens colors; no 3DGS optimization",
              f"element vertex {count}"]
    header += [f"property float {name}" for name in fields]
    header += ["end_header", ""]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with open(temporary, "wb") as file:
            file.write("\n".join(header).encode("ascii"))
            for start in range(0, count, CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, count)
                def array(name):
                    return getattr(gaussians, name)[0, start:stop].detach().float().cpu().numpy()
                means, scales, rotations = array("means"), array("scales"), array("rotations")
                sh, opacity = array("harmonics"), array("opacities").reshape(-1, 1)
                if (not all(np.isfinite(a).all() for a in (means, scales, rotations, sh, opacity)) or
                        (scales <= 0).any() or (opacity < 0).any() or (opacity > 1).any() or
                        (np.linalg.norm(rotations, axis=1) < 1e-8).any()):
                    raise ValueError("Invalid Gaussian parameters; refusing to write a corrupt PLY")
                opacity = np.clip(opacity, 1e-6, 1 - 1e-6)
                values = np.concatenate([
                    means, np.zeros_like(means), sh[:, :, 0],
                    sh[:, :, 1:].reshape(stop - start, -1),
                    np.log(opacity) - np.log1p(-opacity), np.log(scales), rotations,
                ], axis=1)
                np.asarray(values, dtype="<f4").tofile(file)
        temporary.replace(output_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return str(output_path)


class LensAlignmentError(ValueError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def load_rgb(path):
    # Match DA3's PIL pixel orientation / ICC handling: upstream handles preprocessing.
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def resize_intrinsics(intrinsic, source_hw, target_hw):
    k = np.asarray(intrinsic, dtype=np.float64).copy()
    k[0] *= target_hw[1] / source_hw[1]
    k[1] *= target_hw[0] / source_hw[0]
    return k


def project(points, extrinsic, intrinsic):
    camera = points @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    pixels = camera @ intrinsic.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = pixels[:, :2] / pixels[:, 2:3]
    return uv, camera[:, 2]


def decompose_same_center(homography, base_intrinsic, allow_skew=False):
    """H = K_target R_relative inv(K_long), with zero-skew pinhole output."""
    matrix = np.asarray(homography, dtype=np.float64) @ base_intrinsic
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError("Singular / non-finite lens homography")
    if np.linalg.det(matrix) < 0:
        matrix = -matrix
    k, rotation = rq(matrix)
    signs = np.diag(np.where(np.diag(k) < 0, -1.0, 1.0))
    k, rotation = k @ signs, signs @ rotation
    k /= k[2, 2]
    if np.linalg.det(rotation) < 0 or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("Invalid same-center camera decomposition")
    if not allow_skew and abs(k[0, 1]) / min(k[0, 0], k[1, 1]) > MAX_SKEW_RATIO:
        raise ValueError("Large fitted skew: check matching, distortion or same-center assumption")
    # COLMAP PINHOLE and the renderer use fx, fy, cx, cy.
    if not allow_skew:
        k[0, 1] = 0
    return k, rotation


def fit_same_center(p0, p1, homography, base_intrinsic, target_hw):
    """Fit zero-skew K and rotation to inliers, all in matching-image pixels.

    RQ is only an initializer. Its skew is a diagnostic, not an acceptance gate:
    the fixed DA3 intrinsic estimate and noisy homography may not decompose into
    an exactly zero-skew camera. Acceptance uses the fitted image-space errors.
    """
    initial_k, initial_r = decompose_same_center(homography, base_intrinsic, allow_skew=True)
    h, w = target_hw
    side = max(h, w)
    rays = np.column_stack([p0, np.ones(len(p0))]) @ np.linalg.inv(base_intrinsic).T
    def unpack(parameters):
        fx, fy = np.exp(parameters[:2])
        k = np.array([[fx, 0, parameters[2]], [0, fy, parameters[3]], [0, 0, 1.]])
        return k, Rotation.from_rotvec(parameters[4:]).as_matrix()
    def residual(parameters):
        k, r = unpack(parameters)
        camera = rays @ r.T
        projected = camera @ k.T
        z = projected[:, 2:3]
        z = np.where(abs(z) < 1e-8, np.where(z < 0, -1e-8, 1e-8), z)
        return (projected[:, :2] / z - p1).ravel()
    lower = [np.log(side * .05)] * 2 + [-.5*w, -.5*h] + [-np.pi] * 3
    upper = [np.log(side * 100)] * 2 + [1.5*w, 1.5*h] + [np.pi] * 3
    initial = np.r_[np.log(initial_k[[0, 1], [0, 1]]), initial_k[:2, 2],
                    Rotation.from_matrix(initial_r).as_rotvec()]
    initial = np.clip(initial, np.array(lower) + 1e-7, np.array(upper) - 1e-7)
    fit = least_squares(residual, initial, bounds=(lower, upper), loss="soft_l1",
                        f_scale=2.0, x_scale="jac", max_nfev=300)
    k, rotation = unpack(fit.x)
    errors = np.linalg.norm(residual(fit.x).reshape(-1, 2), axis=1)
    forward = (rays @ rotation.T)[:, 2] > 1e-6
    stats = dict(initial_skew_ratio=float(abs(initial_k[0, 1]) /
                                         min(initial_k[0, 0], initial_k[1, 1])),
                 median_error_px=float(np.median(errors)), p95_error_px=float(np.percentile(errors, 95)),
                 optimizer_success=bool(fit.success), optimizer_message=str(fit.message),
                 intrinsic_matching=k.tolist(), relative_rotation=rotation.tolist(),
                 positive_depth_fraction=float(forward.mean()))
    if (not np.isfinite(errors).all() or not forward.all() or
            stats["median_error_px"] > MAX_MEDIAN_ERROR or stats["p95_error_px"] > MAX_P95_ERROR):
        raise LensAlignmentError(
            f"Zero-skew same-center fit rejected: median={stats['median_error_px']:.2f}px, "
            f"p95={stats['p95_error_px']:.2f}px, initial_skew={stats['initial_skew_ratio']:.4f}",
            stats)
    return k, rotation, stats


def _matching_image(rgb):
    h, w = rgb.shape[:2]
    scale = min(1.0, MATCH_MAX_SIDE / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), np.diag([size[0] / w, size[1] / h, 1.0])


def _match_lens_once(base_rgb, target_rgb, base_intrinsic):
    """Mutual SIFT + RANSAC; reject failure instead of inventing camera parameters."""
    source, source_scale = _matching_image(base_rgb)
    target, target_scale = _matching_image(target_rgb)
    if not hasattr(cv2, "SIFT_create"):
        raise RuntimeError("This experiment needs an OpenCV build with SIFT_create")
    sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES)
    kp0, desc0 = sift.detectAndCompute(source, None)
    kp1, desc1 = sift.detectAndCompute(target, None)
    if desc0 is None or desc1 is None:
        raise ValueError("No SIFT descriptors found for lens alignment")
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def ratio_pairs(a, b):
        return {(m.queryIdx, m.trainIdx) for pair in matcher.knnMatch(a, b, k=2)
                if len(pair) == 2 for m, n in [pair] if m.distance < RATIO_TEST * n.distance}
    pairs = sorted(ratio_pairs(desc0, desc1) &
                   {(b, a) for a, b in ratio_pairs(desc1, desc0)})
    if len(pairs) < MIN_INLIERS:
        raise ValueError(f"Only {len(pairs)} mutual SIFT matches; need {MIN_INLIERS}")
    p0 = np.float64([kp0[a].pt for a, _ in pairs])
    p1 = np.float64([kp1[b].pt for _, b in pairs])
    cv2.setRNGSeed(43)
    h_small, mask = cv2.findHomography(p0, p1, cv2.RANSAC, RANSAC_PIXELS,
                                     maxIters=10000, confidence=0.999)
    if h_small is None or mask is None:
        raise ValueError("Lens homography estimation failed")
    inlier = mask.ravel().astype(bool)
    if inlier.sum() < MIN_INLIERS or inlier.mean() < MIN_INLIER_RATIO:
        raise ValueError(f"Unreliable homography: {inlier.sum()}/{len(pairs)} inliers")
    # Require matches to cover area, rather than a tiny collinear patch.
    hull_area = cv2.contourArea(cv2.convexHull(p1[inlier].astype(np.float32)))
    if hull_area < 0.01 * target.size:
        raise ValueError("Lens matches cover less than 1% of target image")
    homography = np.linalg.inv(target_scale) @ h_small @ source_scale
    diagnostics = dict(matches=len(pairs), inliers=int(inlier.sum()),
                       homography=homography.tolist(), error_coordinate_system="resized target pixels",
                       source_match_scale=source_scale.tolist(), target_match_scale=target_scale.tolist(),
                       source_inliers=p0[inlier][:300].tolist(), target_inliers=p1[inlier][:300].tolist())
    try:
        k_small, rotation, fit_stats = fit_same_center(
            p0[inlier], p1[inlier], h_small, source_scale @ base_intrinsic, target.shape)
    except LensAlignmentError as error:
        diagnostics.update(error.diagnostics)
        raise LensAlignmentError(str(error), diagnostics) from error
    k = np.linalg.inv(target_scale) @ k_small
    diagnostics.update(fit_stats, intrinsic=k.tolist())
    return k, rotation, diagnostics


def match_lens(base_rgb, target_rgb, base_intrinsic):
    """Try the full image, then centered source crops to bridge focal-length gaps.

    All attempts retain mutual matching, inlier, coverage and camera-fit checks.
    Crop pixels / intrinsics are transformed back to the original source frame.
    """
    h,w = base_rgb.shape[:2]
    attempts = []
    for factor in (1.0,) + CROP_MATCH_FACTORS:
        cw,ch = max(1,round(w/factor)),max(1,round(h/factor))
        if min(cw,ch) < 32 and factor != 1:
            continue
        left,top = (w-cw)//2,(h-ch)//2
        transform = np.array([[1.,0,-left],[0,1.,-top],[0,0,1.]])
        source = base_rgb[top:top+ch,left:left+cw]
        if factor != 1:
            # Match crop and target at comparable image sizes: changing the crop
            # alone would not bridge the feature-scale gap for a telephoto view.
            side = min(MATCH_MAX_SIDE,max(target_rgb.shape[:2]))
            scale = side/max(ch,cw)
            size = (max(1,round(cw*scale)),max(1,round(ch*scale)))
            source = cv2.resize(source,size,interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
            transform = np.diag([size[0]/cw,size[1]/ch,1.])@transform
        try:
            k,r,stats = _match_lens_once(
                source,target_rgb,transform@base_intrinsic)
        except (ValueError,cv2.error) as error:
            attempts.append(dict(crop_factor=factor,status="failed",error=str(error),
                                 diagnostics=getattr(error,"diagnostics",{})))
            continue
        stats = dict(stats)
        if "homography" in stats:
            stats["homography"] = (np.asarray(stats["homography"])@transform).tolist()
        if "source_match_scale" in stats:
            stats["source_match_scale"] = (np.asarray(stats["source_match_scale"])@transform).tolist()
        attempts.append(dict(crop_factor=factor,status="ok"))
        stats.update(matching_strategy="full" if factor == 1 else "center_crop",
                     source_crop_box=[left,top,left+cw,top+ch],scale_attempts=attempts)
        return k,r,stats
    detail = "; ".join(f"crop={a['crop_factor']}: {a['error']}" for a in attempts)
    raise LensAlignmentError(f"All scale-aware SIFT attempts failed: {detail}",dict(attempts=attempts))


def _sample(rgb, uv):
    # Bilinear CPU sampling in bounded chunks, retaining full-resolution texture.
    x = np.clip(uv[:, 0], 0, rgb.shape[1] - 1)
    y = np.clip(uv[:, 1], 0, rgb.shape[0] - 1)
    x0, y0 = x.astype(np.int64), y.astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, rgb.shape[1] - 1), np.minimum(y0 + 1, rgb.shape[0] - 1)
    ax, ay = (x - x0)[:, None], (y - y0)[:, None]
    return ((1-ax)*(1-ay)*rgb[y0, x0] + ax*(1-ay)*rgb[y0, x1]
            + (1-ax)*ay*rgb[y1, x0] + ax*ay*rgb[y1, x1]) / 255.0


def fuse_colors(points, images, extrinsics, intrinsics):
    """Visible shared-center rays: use highest pixel density, feather at borders.

    No new points / geometry. Back-facing and out-of-frame points are never sampled.
    The long reference z-buffer rejects occluded points on the same reference ray.
    """
    names = list(images)
    base = names.index("long.jpg")
    density = np.sqrt(intrinsics[:, 0, 0] * intrinsics[:, 1, 1])
    order = [base] + [i for i in np.argsort(density) if i != base and density[i] > density[base]]
    result = np.zeros((len(points), 3), dtype=np.float32)
    covered = np.zeros(len(points), dtype=bool)
    counts = {name: 0 for name in names}
    base_uv, base_z = project(points, extrinsics[base], intrinsics[base])
    bh, bw = images["long.jpg"].shape[:2]
    valid = (np.isfinite(base_uv).all(1) & (base_z > 1e-6) &
             (base_uv[:, 0] >= 0) & (base_uv[:, 0] < bw) &
             (base_uv[:, 1] >= 0) & (base_uv[:, 1] < bh))
    ids = np.flatnonzero(valid)
    bins = base_uv[ids].astype(np.int64)
    bins = bins[:, 1] * bw + bins[:, 0]
    nearest = np.full(bh * bw, np.inf, dtype=np.float32)
    np.minimum.at(nearest, bins, base_z[ids])
    visible = np.zeros(len(points), dtype=bool)
    visible[ids] = base_z[ids] <= nearest[bins] * 1.05
    for start in range(0, len(points), CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, len(points))
        chunk = points[start:stop]
        for i in order:
            rgb = images[names[i]]
            h, w = rgb.shape[:2]
            uv, z = project(chunk, extrinsics[i], intrinsics[i])
            good = (visible[start:stop] & np.isfinite(uv).all(1) & (z > 1e-6) &
                    (uv[:, 0] >= 0) & (uv[:, 0] <= w-1) &
                    (uv[:, 1] >= 0) & (uv[:, 1] <= h-1))
            local = np.flatnonzero(good)
            if not len(local):
                continue
            samples = _sample(rgb, uv[local])
            if i == base:
                weight = np.ones(len(local))
            else:
                border = np.minimum.reduce([uv[local, 0], w-1-uv[local, 0],
                                            uv[local, 1], h-1-uv[local, 1]])
                weight = np.clip(border / max(1, FEATHER_FRACTION * min(h, w)), 0, 1)
                weight = weight * weight * (3 - 2 * weight)
            global_ids = start + local
            result[global_ids] = ((1-weight[:, None])*result[global_ids] + weight[:, None]*samples)
            covered[global_ids] |= weight > 0
            counts[names[i]] += int((weight > 0).sum())
    return result, covered, counts


def prepare_long_geometry(prediction, image_paths, export_dir):
    """Return three cameras in prediction coordinates; preserve one-view geometry."""
    paths = {Path(p).name: p for p in image_paths}
    names = sorted(paths)
    images = {name: load_rgb(paths[name]) for name in names}
    if prediction.depth.shape[0] != 1 or prediction.extrinsics.shape[0] != 1:
        raise ValueError("Expected DA3 inference on long.jpg only")
    base_hw = images["long.jpg"].shape[:2]
    pred_hw = prediction.depth.shape[-2:]
    base_k = resize_intrinsics(prediction.intrinsics[0], pred_hw, base_hw)
    base_e = np.asarray(prediction.extrinsics[0])[:3, :4].copy()
    cameras, intrinsics, diagnostics = [], [], {}
    for name in names:
        if name == "long.jpg":
            k, rotation = base_k.copy(), np.eye(3)
        else:
            try:
                k, rotation, diagnostics[name] = match_lens(images["long.jpg"], images[name], base_k)
            except (ValueError, cv2.error) as error:
                failure = dict(source="long.jpg", status="failed", failed_image=name, error=str(error),
                               input_names=names, completed_matches=diagnostics,
                               failed_match=getattr(error, "diagnostics", {}))
                Path(export_dir).mkdir(parents=True, exist_ok=True)
                with open(Path(export_dir) / "long_geometry_alignment.json", "w", encoding="utf-8") as file:
                    json.dump(failure, file, indent=2)
                raise ValueError(f"{name} alignment to long.jpg failed: {error}") from error
        # E_i = R_relative E_long: exactly the same optical center, no triangulation.
        cameras.append(rotation @ base_e)
        intrinsics.append(k)
    cameras = np.asarray(cameras, dtype=np.float32)
    pixel_ks = np.asarray(intrinsics)
    world_cameras = cameras.copy()
    scale = prediction.scale_factor if prediction.is_metric else None
    if scale is not None:
        world_cameras[:, :3, 3] /= scale
    means = prediction.gaussians.means.detach().float().cpu().numpy().reshape(-1, 3)
    if len(means) != int(np.prod(prediction.depth.shape)):
        raise ValueError("Expected one Gaussian per long.jpg processed pixel")
    colors, covered, counts = fuse_colors(means, images, world_cameras, pixel_ks)
    sh = prediction.gaussians.harmonics
    # Keep the original learned appearance outside valid projected / visible rays.
    flat_sh = sh.reshape(-1, 3, sh.shape[-1]).clone()
    index = np.flatnonzero(covered)
    flat_sh[index.tolist()] = 0
    flat_sh[index.tolist(), :, 0] = sh.new_tensor((colors[index] - 0.5) / SH_C0)
    prediction.gaussians.harmonics = flat_sh.reshape(sh.shape)
    # COLMAP point colors must agree with the fused Gaussian colors, not the old image.
    fused = prediction.processed_images.reshape(-1, 3).copy()
    fused[index] = np.rint(np.clip(colors[index], 0, 1) * 255).astype(np.uint8)
    prediction.processed_images = fused.reshape(prediction.processed_images.shape)
    proc_ks = np.stack([resize_intrinsics(k, images[name].shape[:2], pred_hw)
                        for name, k in zip(names, pixel_ks)]).astype(np.float32)
    diagnostics.update(source="long.jpg", input_names=names, colored_points=counts,
                       geometry_points=len(means), covered_points=int(covered.sum()),
                       extrinsics=cameras.tolist(), intrinsics_processed=proc_ks.tolist(),
                       processed_hw=list(pred_hw))
    Path(export_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(export_dir) / "long_geometry_alignment.json", "w", encoding="utf-8") as file:
        json.dump(diagnostics, file, indent=2)
    return cameras, proc_ks, diagnostics
