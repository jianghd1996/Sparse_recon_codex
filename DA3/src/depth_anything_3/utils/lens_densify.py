"""Add texture samples on the long-derived surface, without another depth model."""
import copy
import json
from pathlib import Path

import numpy as np

from .long_geometry import load_rgb, project, resize_intrinsics, _sample, SH_C0, FEATHER_FRACTION

MAX_NEW_PER_LENS = 400_000
MAX_NEW_TOTAL = 800_000
MAX_RELATIVE_DEPTH_JUMP = 0.05
MAX_CHILD_SCALE_RATIO = 0.9


def _warp(uv, homography):
    p = np.column_stack([uv, np.ones(len(uv))]) @ homography.T
    good = np.isfinite(p).all(1) & (p[:, 2] > 1e-8)
    result = np.full((len(uv), 2), np.nan)
    result[good] = p[good, :2] / p[good, 2:3]
    return result


def _feather(uv, hw):
    h, w = hw
    edge = np.minimum.reduce([uv[:, 0], w-1-uv[:, 0], uv[:, 1], h-1-uv[:, 1]])
    weight = np.clip(edge / max(1., FEATHER_FRACTION * min(h, w)), 0, 1)
    weight = np.nan_to_num(weight, nan=0.)
    return weight * weight * (3 - 2 * weight)


def _opacity_with_weight(opacity, weight):
    # Blend optical thickness rather than adding full-opacity duplicate layers.
    return -np.expm1(np.log1p(-np.clip(opacity, 0, 1-1e-6)) * weight)


def densify_arrays(attributes, image_hw, cameras, intrinsics, images):
    """CPU surface resampling; cameras / K use world / original-image coordinates.

    Base grid is long's original Gaussian grid. Interpolate its camera-space
    depth only inside valid 2x2 cells, then place samples on the corresponding
    long camera rays. This introduces no independently estimated geometry.
    """
    result = {name: np.array(value, copy=True) for name, value in attributes.items()}
    height, width = image_hw
    original_count = len(result["means"])
    if original_count != height * width:
        raise ValueError("Densification requires one original long Gaussian per depth-grid pixel")
    names = list(images)
    base = names.index("long.jpg")
    base_e = cameras[base]
    base_k = resize_intrinsics(intrinsics[base], images["long.jpg"].shape[:2], image_hw)
    grid_z = (result["means"] @ base_e[:, :3].T + base_e[:, 3])[:, 2].reshape(height, width)
    grid_opacity = result["opacities"].reshape(height,width)
    density = np.sqrt(intrinsics[:, 0, 0] * intrinsics[:, 1, 1])
    order = [i for i in np.argsort(density) if names[i] != "long.jpg" and density[i] > density[base]]
    # Track each added point's reference cell so later close samples can replace mid.
    parents = np.arange(original_count)
    summary = dict(base_points=original_count, output_points=original_count, lenses={})
    for i in order:
        name, rgb = names[i], images[names[i]]
        h, w = rgb.shape[:2]
        budget = min(MAX_NEW_PER_LENS, MAX_NEW_TOTAL - (len(parents)-original_count))
        if budget <= 0:
            break
        step = max(1, int(np.ceil(np.sqrt(h*w / budget))))
        yy, xx = np.meshgrid(np.arange(step/2-.5, h-1, step),
                             np.arange(step/2-.5, w-1, step), indexing="ij")
        uv = np.column_stack([xx.ravel(), yy.ravel()])
        # Same optical center: this mapping is depth-independent and handles rotation.
        homography = base_k @ base_e[:, :3] @ cameras[i, :, :3].T @ np.linalg.inv(intrinsics[i])
        source = _warp(uv, homography)
        dx = _warp(uv + [step, 0], homography) - source
        dy = _warp(uv + [0, step], homography) - source
        area = abs(dx[:, 0]*dy[:, 1] - dx[:, 1]*dy[:, 0])
        valid = (np.isfinite(source).all(1) & np.isfinite(area) &
                 (area > 0) & (area < MAX_CHILD_SCALE_RATIO**2) &
                 (source[:, 0] >= 0) & (source[:, 0] < width-1) &
                 (source[:, 1] >= 0) & (source[:, 1] < height-1))
        uv, source, area = uv[valid], source[valid], area[valid]
        x, y = np.floor(source).astype(int).T
        z4 = np.column_stack([grid_z[y,x], grid_z[y,x+1], grid_z[y+1,x], grid_z[y+1,x+1]])
        a4 = np.column_stack([grid_opacity[y,x],grid_opacity[y,x+1],
                              grid_opacity[y+1,x],grid_opacity[y+1,x+1]])
        good_depth = (np.isfinite(z4).all(1) & (z4.min(1) > 1e-6) &
                      np.isfinite(a4).all(1) & (a4.min(1) > 0) &
                      ((z4.max(1)-z4.min(1)) <= MAX_RELATIVE_DEPTH_JUMP*z4.mean(1)))
        edge_rejected = int((~good_depth).sum())
        uv, source, area, z4 = uv[good_depth], source[good_depth], area[good_depth], z4[good_depth]
        x, y = np.floor(source).astype(int).T
        ax, ay = source[:,0]-x, source[:,1]-y
        z = (z4 * np.column_stack([(1-ax)*(1-ay), ax*(1-ay), (1-ax)*ay, ax*ay])).sum(1)
        source_parent = np.rint(source).astype(int)
        source_parent = source_parent[:,1]*width + source_parent[:,0]
        weight = _feather(uv, (h,w))
        source_opacity = np.asarray(attributes["opacities"]).reshape(-1)[source_parent]
        good = (weight > 0) & np.isfinite(source_opacity) & (source_opacity > 0)
        uv, source, area, z, source_parent, weight, source_opacity = [
            item[good] for item in (uv, source, area, z, source_parent, weight, source_opacity)]
        summary["lenses"][name] = dict(added_points=len(z), grid_step=step,
                                        depth_edge_rejected=edge_rejected)
        if not len(z):
            continue
        rays = np.column_stack([source, np.ones(len(z))]) @ np.linalg.inv(base_k).T
        new_means = (rays*z[:,None] - base_e[:,3]) @ base_e[:, :3]
        scale_ratio = np.sqrt(area)
        new_scales = attributes["scales"][source_parent] * scale_ratio[:,None]
        # Fade only the estimated surface area actually covered by valid child samples.
        coverage = np.clip(np.bincount(source_parent, weights=area*weight,
                                      minlength=original_count), 0, 1)
        old_uv, old_z = project(result["means"], cameras[i], intrinsics[i])
        old_weight = np.minimum(coverage[parents], _feather(old_uv, (h,w)))
        old_weight[old_z <= 0] = 0
        old_shape = result["opacities"].shape
        result["opacities"] = _opacity_with_weight(
            result["opacities"].reshape(-1), 1-old_weight).reshape(old_shape)
        sh = np.zeros((len(z), 3, attributes["harmonics"].shape[-1]), dtype=np.float32)
        sh[:,:,0] = (_sample(rgb, uv) - .5) / SH_C0
        children = dict(means=new_means, scales=new_scales,
                        rotations=attributes["rotations"][source_parent], harmonics=sh,
                        opacities=_opacity_with_weight(source_opacity, weight).reshape(
                            (len(z),) + attributes["opacities"].shape[1:]))
        for key in result:
            result[key] = np.concatenate([result[key], children[key]], axis=0)
        parents = np.concatenate([parents, source_parent])
        summary["lenses"][name]["median_scale_ratio"] = float(np.median(scale_ratio))
    summary["output_points"] = len(parents)
    return result, summary


def densify_lens_gaussians(prediction, cameras, intrinsics_processed, image_paths, export_dir):
    """Return a separate Gaussian scene; keep the original grid usable by COLMAP."""
    paths = sorted(image_paths, key=lambda path: Path(path).name)
    images = {Path(path).name: load_rgb(path) for path in paths}
    hw = prediction.depth.shape[-2:]
    intrinsics = np.stack([resize_intrinsics(k, hw, images[Path(path).name].shape[:2])
                           for path, k in zip(paths, intrinsics_processed)])
    world_cameras = cameras.copy()
    if prediction.is_metric and prediction.scale_factor is not None:
        world_cameras[:, :3, 3] /= prediction.scale_factor
    gs = prediction.gaussians
    keys = ("means", "scales", "rotations", "harmonics", "opacities")
    attributes = {key: getattr(gs, key)[0].detach().float().cpu().numpy() for key in keys}
    arrays, stats = densify_arrays(attributes, hw, world_cameras, intrinsics, images)
    output = copy.copy(gs)
    for key in keys:
        setattr(output, key, getattr(gs, key).new_tensor(arrays[key][None]))
    Path(export_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(export_dir)/"densification.json", "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)
    return output, stats
