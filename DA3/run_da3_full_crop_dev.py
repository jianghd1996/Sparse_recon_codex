import glob, os, torch
from depth_anything_3.api import DepthAnything3
from pathlib import Path
from PIL import Image
import numpy as np
from loguru import logger
import pycolmap
import gc
import trimesh
import time
import copy


def _build_pycolmap_intri(fidx, intrinsics, camera_type, extra_params=None):
    """
    Helper function to get camera parameters based on camera type.

    Args:
        fidx: Frame index
        intrinsics: Camera intrinsic parameters
        camera_type: Type of camera model
        extra_params: Additional parameters for certain camera types

    Returns:
        pycolmap_intri: NumPy array of camera parameters
    """
    if camera_type == "PINHOLE":
        pycolmap_intri = np.array(
            [intrinsics[fidx][0, 0], intrinsics[fidx][1, 1], intrinsics[fidx][0, 2], intrinsics[fidx][1, 2]]
        )
    elif camera_type == "SIMPLE_PINHOLE":
        focal = (intrinsics[fidx][0, 0] + intrinsics[fidx][1, 1]) / 2
        pycolmap_intri = np.array([focal, intrinsics[fidx][0, 2], intrinsics[fidx][1, 2]])
    elif camera_type == "SIMPLE_RADIAL":
        raise NotImplementedError("SIMPLE_RADIAL is not supported yet")
        focal = (intrinsics[fidx][0, 0] + intrinsics[fidx][1, 1]) / 2
        pycolmap_intri = np.array([focal, intrinsics[fidx][0, 2], intrinsics[fidx][1, 2], extra_params[fidx][0]])
    else:
        raise ValueError(f"Camera type {camera_type} is not supported yet")

    return pycolmap_intri

def interpolate_intrinsics(matrices, m):
    """
    将n个3×3矩阵线性插值为m个3×3矩阵
    
    参数:
        matrices: 形状为(n, 3, 3)的numpy数组，包含n个原始矩阵
        m: 插值后的矩阵数量
        
    返回:
        形状为(m, 3, 3)的numpy数组，包含m个插值后的矩阵
    """
    n = len(matrices)
    if n <= 1:
        raise ValueError("至少需要2个矩阵进行插值")
    
    # 生成原始序列和插值序列的位置参数（0到1之间）
    original_pos = np.linspace(0, 1, n)
    interp_pos = np.linspace(0, 1, m)
    
    # 初始化插值结果
    interpolated = np.zeros((m, 3, 3))
    
    # 对每个位置进行插值
    for i, pos in enumerate(interp_pos):
        # 找到当前位置所在的区间
        idx = np.searchsorted(original_pos, pos) - 1
        idx = np.clip(idx, 0, n-2)  # 确保索引在有效范围内
        
        # 获取区间的两个端点
        t0, t1 = original_pos[idx], original_pos[idx+1]
        m0, m1 = matrices[idx], matrices[idx+1]
        
        # 计算插值比例
        if t1 == t0:
            alpha = 0.0
        else:
            alpha = (pos - t0) / (t1 - t0)
        
        # 线性插值：m = (1-alpha)*m0 + alpha*m1
        interpolated[i] = (1 - alpha) * m0 + alpha * m1
    
    return interpolated

def interpolate_intrinsics_sparse_view(matrices, gen_index, view_num):
    """
    将n个3×3矩阵线性插值为m个3×3矩阵
    
    参数:
        matrices: 形状为(n, 3, 3)的numpy数组，包含n个原始矩阵
        m: 插值后的矩阵数量
        
    返回:
        形状为(m, 3, 3)的numpy数组，包含m个插值后的矩阵
    """
    # n = len(matrices)
    # if n <= 1:
    #     raise ValueError("至少需要2个矩阵进行插值")
    
    interpolated = np.zeros((len(gen_index) * view_num, 3, 3))

    for i in range(len(gen_index)):
        t0, t1 = gen_index[i][0][0], gen_index[i][-1][0]
        m0, m1 = matrices[t0], matrices[t1]

        for j in range(view_num):
            alpha = 1.0 * j / (view_num-1)
            interpolated[i*view_num + j] = (1 - alpha) * m0 + alpha * m1
    
    return interpolated



def batch_np_matrix_to_pycolmap_wo_track(
    points3d,
    points_xyf,
    points_rgb,
    extrinsics,
    intrinsics,
    image_ori_size,
    image_names,
    use_new_view=True,
    shared_camera=False,
    camera_type="PINHOLE",
):
    """
    Convert Batched NumPy Arrays to PyCOLMAP

    Different from batch_np_matrix_to_pycolmap, this function does not use tracks.

    It saves points3d to colmap reconstruction format only to serve as init for Gaussians or other nvs methods.

    Do NOT use this for BA.
    """
    # points3d: Px3
    # points_xyf: Px3, with x, y coordinates and frame indices
    # points_rgb: Px3, rgb colors
    # extrinsics: Nx3x4
    # intrinsics: Nx3x3
    # image_size: 2, assume all the frames have been padded to the same size
    # where N is the number of frames and P is the number of tracks

    N = len(extrinsics)
    P = len(points3d)

    # Reconstruction object, following the format of PyCOLMAP/COLMAP
    reconstruction = pycolmap.Reconstruction()

    for vidx in range(P):
        reconstruction.add_point3D(points3d[vidx], pycolmap.Track(), points_rgb[vidx] * 255)

    # PyCOLMAP 3.10/3.11 store poses on Image; newer releases use Rig/Frame.
    use_rig_frames = hasattr(pycolmap, "Rig") and hasattr(pycolmap, "Frame")
    camera = None
    # frame idx
    for fidx in range(N):
        # set camera
        if camera is None or (not shared_camera):
            pycolmap_intri = _build_pycolmap_intri(fidx, intrinsics, camera_type)

            camera = pycolmap.Camera(
                model=camera_type, width=image_ori_size[0], height=image_ori_size[1], params=pycolmap_intri, camera_id=fidx + 1
            )

            # add camera
            reconstruction.add_camera(camera)

            if use_rig_frames:
                rig = pycolmap.Rig()
                rig.rig_id = camera.camera_id
                rig.add_ref_sensor(camera.sensor_id)
                reconstruction.add_rig(rig)

        # set image
        cam_from_world = pycolmap.Rigid3d(
            pycolmap.Rotation3d(extrinsics[fidx][:3, :3]), extrinsics[fidx][:3, 3]
        )  # Rot and Trans

        if use_new_view:
            if fidx < len(image_names):
                extent = image_names[fidx][-4:]
                img_name = image_names[fidx]
            else:
                extent = '.png'
                img_name = str(fidx - len(image_names)).zfill(3) + extent
        else: 
            img_name = image_names[fidx]

        if use_rig_frames:
            image = pycolmap.Image(
                image_id=fidx + 1, name=img_name, camera_id=camera.camera_id
            )
            frame = pycolmap.Frame()
            frame.frame_id = fidx + 1
            frame.rig_id = camera.camera_id
            frame.add_data_id(image.data_id)
            frame.rig_from_world = cam_from_world
            reconstruction.add_frame(frame)
            image.frame_id = frame.frame_id
        else:
            image = pycolmap.Image(
                id=fidx + 1, name=img_name, camera_id=camera.camera_id,
                cam_from_world=cam_from_world,
            )
        reconstruction.add_image(image)
        if not use_rig_frames:
            reconstruction.register_image(image.image_id)

    return reconstruction


def create_pixel_coordinate_grid(num_frames, height, width):
    """
    Creates a grid of pixel coordinates and frame indices for all frames.
    Returns:
        tuple: A tuple containing:
            - points_xyf (numpy.ndarray): Array of shape (num_frames, height, width, 3)
                                            with x, y coordinates and frame indices
            - y_coords (numpy.ndarray): Array of y coordinates for all frames
            - x_coords (numpy.ndarray): Array of x coordinates for all frames
            - f_coords (numpy.ndarray): Array of frame indices for all frames
    """
    # Create coordinate grids for a single frame
    y_grid, x_grid = np.indices((height, width), dtype=np.float32)
    x_grid = x_grid[np.newaxis, :, :]
    y_grid = y_grid[np.newaxis, :, :]

    # Broadcast to all frames
    x_coords = np.broadcast_to(x_grid, (num_frames, height, width))
    y_coords = np.broadcast_to(y_grid, (num_frames, height, width))

    # Create frame indices and broadcast
    f_idx = np.arange(num_frames, dtype=np.float32)[:, np.newaxis, np.newaxis]
    f_coords = np.broadcast_to(f_idx, (num_frames, height, width))

    # Stack coordinates and frame indices
    points_xyf = np.stack((x_coords, y_coords, f_coords), axis=-1)

    return points_xyf


def save_sparserecon(prediction, render_result, images_paths, colmap_path, view_num, crop_ratio, export_size=None,
                     input_cameras=None):
    processed_images = prediction.processed_images # np.array
    points_3d_conf = prediction.conf # np.array
    # Geometry remains a single long view; camera metadata contains all three lenses.
    extrinsics = (prediction.extrinsics if input_cameras is None else input_cameras[0]).copy()
    intrinsics = (prediction.intrinsics if input_cameras is None else input_cameras[1]).copy()
    gaussians = prediction.gaussians # torch.tensor
    plys = gaussians.means # torch.tensor
    # opacitys = gaussians.opacities

    if prediction.is_metric:
        scale_factor = prediction.scale_factor
        if scale_factor is not None:
            extrinsics[:, :3, 3] /= scale_factor

    # target size: N * H * W * 3
    N, H, W, _ = processed_images.shape

    plys = plys.reshape(N, H, W, 3)
    # opacitys = opacitys.reshape(N, H, W, 1)

    # export colors
    image_names = []
    ori_rgbs = []
    for ip in images_paths:
        # Keep DA3 inputs separate from numeric generated-frame names.
        image_names.append("input_" + os.path.basename(ip))
        ori_rgbs.append(np.array(Image.open(ip)))
        
    ori_rgbs = np.array(ori_rgbs)

    ori_resolution = (ori_rgbs.shape[2], ori_rgbs.shape[1]) # (w,h)

    num_frames, height, width, _ = plys.shape

    default_intrinsic = intrinsics
    # Change only export pixel coordinates, leaving inference / rendering intact.
    export_size = ori_resolution if export_size is None else tuple(map(int, export_size))
    if len(export_size) != 2 or min(export_size) <= 0:
        raise ValueError(f"Invalid COLMAP export size: {export_size}")
    ori_intrinsic = default_intrinsic.copy()
    ori_intrinsic[:, 0, :] *= export_size[0] / width
    ori_intrinsic[:, 1, :] *= export_size[1] / height

    extrinsic_cp = extrinsics
    intrinsic_cp = np.zeros((len(extrinsics), 3, 3))
    ori_intrinsic_cp = np.zeros((len(extrinsics), 3, 3))
    for idx in range(intrinsic_cp.shape[0]):
        intrinsic_cp[idx] = default_intrinsic[idx]
        ori_intrinsic_cp[idx] = ori_intrinsic[idx]

    if render_result is None:
        extrinsic_render = np.empty((0, 3, 4), dtype=extrinsics.dtype)
        intrinsic_render = np.empty((0, 3, 3), dtype=intrinsics.dtype)
    else:
        # torch: N*3*4, N*3*3
        extrinsic_render = render_result.extrinsics
        gen_index, enhance = render_result.gen_index
        intrinsic_render = interpolate_intrinsics_sparse_view(ori_intrinsic_cp, gen_index[:-1], view_num)
        for i in range(len(enhance)):
            if enhance[i] == 1:
                st = i * view_num
                ed = (i+1) * view_num
                for k in range(st, ed):
                    intrinsic_render[k][0][0] /= crop_ratio
                    intrinsic_render[k][1][1] /= crop_ratio
    

    points_xyf = create_pixel_coordinate_grid(num_frames, height, width)

    # 4. process mask
    thres = np.percentile(points_3d_conf, 20)
    # print(f"filter conf_thres: {thres}")
    masks = points_3d_conf > thres 
    masks = masks

    points_3d = plys.cpu().numpy()[masks]
    points_xyf = points_xyf[masks]
    points_rgb = processed_images[masks]

    extr = np.concatenate((extrinsic_cp, extrinsic_render), 0)
    intr = np.concatenate((ori_intrinsic_cp, intrinsic_render), 0)

    # print(points_3d.shape, points_rgb.shape, extr.shape, intr.shape)
    # print(points_3d[0], points_rgb[0], extr[0], intr[0])

    # logger.info("Converting to COLMAP format")
    reconstruction = batch_np_matrix_to_pycolmap_wo_track(points_3d, points_xyf, points_rgb.astype(np.float32) / 255.0, extr, intr,
                                                          export_size, image_names, use_new_view=True,\
                                                           shared_camera=False, camera_type="PINHOLE")

    # logger.info(f"Saving reconstruction to {colmap_path}")
    sparse_reconstruction_dir = colmap_path
    os.makedirs(sparse_reconstruction_dir, exist_ok=True)
    reconstruction.write(sparse_reconstruction_dir)
    # reconstruction.write_text(sparse_reconstruction_dir)
    # # Save point cloud for fast visualization
    trimesh.PointCloud(points_3d, colors=points_rgb).export(os.path.join(colmap_path, "points3D.ply"))

def report_cuda(tag, device):
    device = torch.device(device)
    if device.type != "cuda":
        return

    torch.cuda.synchronize(device)
    print(
        f"[DA3][pid={os.getpid()}][{device}][{tag}] "
        f"allocated={torch.cuda.memory_allocated(device) / 1024**3:.3f} GiB, "
        f"reserved={torch.cuda.memory_reserved(device) / 1024**3:.3f} GiB",
        flush=True,
    )

class run_DA3(object):
    def __init__(self, model_path, device = torch.device("cuda")):
        self.model = DepthAnything3(model_name="da3nested-giant-large")
        # state_dicts = torch.load(model_path)
        state_dicts = torch.load(model_path, map_location="cpu")
        self.model.load_state_dict(state_dicts["model"], strict=False)
        del state_dicts
        self.model.to('cpu')
        self.device = device
    
    def infer(self, args):

        colmap_path = args.colmap_path
        img_path =  args.data_path
        gs_render_path = args.gs_render_path
        extra_view = args.extra_view

        images = sorted(str(f) for f in Path(img_path).iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"})
        from depth_anything_3.utils.long_geometry import select_lens_images
        images = select_lens_images(images)

        start_time = time.time()
        self.model.to(device=self.device)
        end_time = time.time()
        logger.info(f"load DA3 to gpu. Time: {end_time - start_time} seconds")

        start_time = time.time()
        from depth_anything_3.utils.long_geometry import prepare_long_geometry, save_fused_gaussians

        # No multi-view inference / triangulation: mid supplies texture only in this temporary test.
        long_image = next(path for path in images if Path(path).name == "long.jpg")
        prediction = self.model.inference(
            [long_image], export_dir=None, infer_gs=True, export_format="gs_video",
            use_ray_pose=True, process_res=840, process_res_method="upper_bound_resize")
        # Local DA3 revisions return either Prediction or (Prediction, render_result).
        if isinstance(prediction, tuple):
            prediction = prediction[0]
        # Rendering only needs the prediction; release the DA3 model's GPU memory.
        self.model.to("cpu")
        torch.cuda.empty_cache()
        # Fusion replaces harmonics with a cloned tensor; retain the original for comparison.
        before_fusion = copy.copy(prediction.gaussians)
        cameras, intrinsics, diagnostics = prepare_long_geometry(prediction, images, gs_render_path)
        from depth_anything_3.utils.lens_densify import densify_lens_gaussians
        fused_gaussians, densify_stats = densify_lens_gaussians(
            prediction, cameras, intrinsics, images, gs_render_path)
        logger.info(f"Local surface densification: {densify_stats}")
        fused_ply = save_fused_gaussians(
            fused_gaussians, Path(gs_render_path) / "da3_fused.ply")
        logger.info(f"Saved unoptimized DA3 + projected colors: {fused_ply}")
        from depth_anything_3.utils.fused_preview import render_fused_previews, render_long_to_close_video
        preview_dir = Path(gs_render_path) / "fused_preview_long_mid"
        preview_stats = render_fused_previews(
            before_fusion, fused_gaussians, cameras, intrinsics, images,
            prediction.depth.shape[-2:],
            prediction.scale_factor if prediction.is_metric else None, preview_dir,
        )
        logger.info(f"Saved long/mid still previews: {preview_dir}; "
                    f"points={preview_stats['gaussian_count_after']}, views={preview_stats['views']}")
        zoom_video = render_long_to_close_video(
            fused_gaussians, cameras, intrinsics, images, prediction.depth.shape[-2:],
            prediction.scale_factor if prediction.is_metric else None,
            Path(gs_render_path)/"fused_long_to_mid.mp4", frame_count=args.view_num,
            end_name="mid.jpg")
        logger.info(f"Saved pure Gaussian long-to-mid video: {zoom_video}")
        del before_fusion
        for name in ("mid.jpg",):
            stats = diagnostics[name]
            logger.info(f"[long geometry] {name}: matches={stats['matches']}, "
                        f"inliers={stats['inliers']}, median_error={stats['median_error_px']:.3f}px")
        logger.info(f"[long geometry] points={diagnostics['geometry_points']}, "
                    f"texture coverage={diagnostics['colored_points']}")
        render_result = None
        if getattr(args, "render_trajectory", False):
            from depth_anything_3.utils.export.gs import export_to_gs_video

            world_cameras = cameras.copy()
            if prediction.is_metric and prediction.scale_factor is not None:
                world_cameras[:, :3, 3] /= prediction.scale_factor
            means = prediction.gaussians.means
            render_prediction = copy.copy(prediction)
            render_prediction.gaussians = fused_gaussians
            render_result = export_to_gs_video(
                render_prediction, gs_render_path, crop_ratio=args.crop_ratio,
                view_num=args.view_num, extra_view=extra_view,
                extrinsics=torch.as_tensor(world_cameras, device=means.device, dtype=means.dtype).unsqueeze(0),
                intrinsics=torch.as_tensor(intrinsics, device=means.device, dtype=means.dtype).unsqueeze(0),
            )
        end_time = time.time()
        logger.info(f"Geometry and texture fusion DONE. Time: {end_time - start_time} seconds")

        start_time = time.time()
        save_sparserecon(prediction, render_result, images, colmap_path, args.view_num, args.crop_ratio,
                         export_size=getattr(args, "export_size", None),
                         input_cameras=(cameras, intrinsics))
        end_time = time.time()
        logger.info(f"Saving colmap info DONE. Time: {end_time - start_time} seconds")

        start_time = time.time()
        self.model.to('cpu')
        end_time = time.time()
        logger.info(f"offload DA3 to cpu. Time: {end_time - start_time} seconds")

        prediction = None
        render_infos = None
        
        start_time = time.time()
        gc.collect()
        torch.cuda.empty_cache()
        report_cuda("F: after model infer", self.device)
        end_time = time.time()
        logger.info(f"Clear cache DONE. Time: {end_time - start_time} seconds")

        return render_result

