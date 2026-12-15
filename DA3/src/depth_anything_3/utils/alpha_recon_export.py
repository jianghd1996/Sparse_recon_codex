"""Export multi-frame DA3 depths/estimated cameras as trackless COLMAP + XYZRGB.

The binary layout is COLMAP's public camera/image/point format. No Rig/Frame API
is needed, so this also works with servers running pycolmap 3.10.0. These empty
tracks are for Gaussian initialization, not bundle adjustment.
"""
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .depth_pointcloud import unproject,save_xyzrgb


def write_colmap_model(directory, points, colors, extrinsics, intrinsics, names, image_hw):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    h,w = map(int,image_hw)
    with open(directory/'cameras.bin','wb') as file:
        file.write(struct.pack('<Q',len(names)))
        for index,k in enumerate(intrinsics,start=1):
            file.write(struct.pack('<iiQQ4d',index,1,w,h,k[0,0],k[1,1],k[0,2],k[1,2]))
    with open(directory/'images.bin','wb') as file:
        file.write(struct.pack('<Q',len(names)))
        for index,(name,e) in enumerate(zip(names,extrinsics),start=1):
            q = Rotation.from_matrix(e[:,:3]).as_quat()  # scipy xyzw -> COLMAP wxyz
            file.write(struct.pack('<i7di',index,q[3],q[0],q[1],q[2],*e[:,3],index))
            file.write(name.encode('utf-8')+b'\0')
            file.write(struct.pack('<Q',0))
    dtype = np.dtype([('id','<u8'),('xyz','<f8',(3,)),('rgb','u1',(3,)),
                      ('error','<f8'),('track_length','<u8')])
    with open(directory/'points3D.bin','wb') as file:
        file.write(struct.pack('<Q',len(points)))
        for start in range(0,len(points),65536):
            stop = min(start+65536,len(points))
            records = np.zeros(stop-start,dtype=dtype)
            records['id'] = np.arange(start+1,stop+1)
            records['xyz'],records['rgb'] = points[start:stop],colors[start:stop]
            file.write(records.tobytes())
    save_xyzrgb(np.asarray(points,dtype=np.float32),np.asarray(colors,dtype=np.uint8),directory/'points3D.ply')


def export_depth_reconstruction(prediction, image_paths, work_dir, max_init_points=300000,
                                confidence_percentile=20):
    if max_init_points < 1 or not 0 <= confidence_percentile < 100:
        raise ValueError('Invalid initialization point budget or confidence percentile')
    paths = [Path(path) for path in image_paths]
    names = [path.name for path in paths]
    if len(names) != len(set(names)):
        raise ValueError('Training image names must be unique')
    depth = np.asarray(prediction.depth)
    extrinsics = np.asarray(prediction.extrinsics,dtype=np.float64)[:,:3,:4]
    intrinsics = np.asarray(prediction.intrinsics,dtype=np.float64)
    if depth.ndim != 3 or depth.shape[0] != len(paths) or len(extrinsics) != len(paths) or len(intrinsics) != len(paths):
        raise ValueError('DA3 output count must match every sampled/input image')
    if not np.isfinite(extrinsics).all() or not np.isfinite(intrinsics).all():
        raise ValueError('DA3 returned nonfinite camera parameters')
    native_sizes = []
    for path in paths:
        with Image.open(path) as image:
            native_sizes.append(image.size)
    if len(set(native_sizes)) != 1:
        raise ValueError('Training images must share a fixed canvas before DA3 inference')
    width,height = native_sizes[0]
    n,h,w = depth.shape
    confidence = getattr(prediction,'conf',None)
    if confidence is not None:
        confidence = np.asarray(confidence)
        if confidence.shape != depth.shape:
            raise ValueError('DA3 confidence must match depth shape')
    processed = getattr(prediction,'processed_images',None)
    if processed is not None:
        processed = np.asarray(processed)
        if processed.shape != (n,h,w,3):
            raise ValueError('DA3 processed_images must match depth pixels')
        if processed.dtype != np.uint8:
            processed = np.rint(np.clip(processed,0,1)*255).astype(np.uint8)
    per_view = max(1,max_init_points//n)
    step = max(1,int(np.ceil(np.sqrt(h*w/per_view))))
    yy,xx = np.mgrid[0:h:step,0:w:step]
    uv = np.column_stack([xx.ravel(),yy.ravel()])
    all_points,all_colors,counts = [],[],[]
    for i,path in enumerate(paths):
        z = depth[i,yy,xx].ravel()
        good = np.isfinite(z)&(z > 0)
        if confidence is not None:
            full_valid = np.isfinite(confidence[i])&np.isfinite(depth[i])&(depth[i] > 0)
            if full_valid.any():
                threshold = np.percentile(confidence[i][full_valid],confidence_percentile)
                sampled_conf = confidence[i,yy,xx].ravel()
                good &= np.isfinite(sampled_conf)&(sampled_conf >= threshold)
            else:
                good[:] = False
        xyz = unproject(uv[good],z[good],intrinsics[i],extrinsics[i]).astype(np.float32)
        if processed is not None:
            rgb = processed[i,yy,xx].reshape(-1,3)[good]
        else:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert('RGB').resize((w,h),Image.Resampling.BILINEAR))[yy,xx].reshape(-1,3)[good]
        all_points.append(xyz)
        all_colors.append(rgb)
        counts.append(len(xyz))
    points,colors = np.concatenate(all_points),np.concatenate(all_colors)
    if not len(points):
        raise ValueError('DA3 has no valid initialization points')
    if len(points) > max_init_points:
        ids = np.linspace(0,len(points)-1,max_init_points,dtype=int)
        points,colors = points[ids],colors[ids]
    native_ks = intrinsics.copy()
    native_ks[:,0,:] *= width/w
    native_ks[:,1,:] *= height/h
    work_dir = Path(work_dir)
    sparse = work_dir/'sparse'/'0'
    # Depth and translation are used together; never apply Gaussian scale_factor here.
    write_colmap_model(sparse,points,colors,extrinsics,native_ks,names,(height,width))
    np.savez_compressed(work_dir/'da3_cameras.npz',extrinsics=extrinsics,intrinsics=native_ks,
                        image_names=np.asarray(names))
    centers = np.stack([-np.linalg.solve(e[:,:3],e[:,3]) for e in extrinsics])
    stats = dict(image_count=n,image_names=names,training_hw=[height,width],depth_hw=[h,w],
                 init_points=len(points),point_budget=max_init_points,point_sample_step=step,
                 point_candidates_per_view=counts,confidence_percentile=confidence_percentile,
                 camera_source='DA3 multi-frame estimates; no alpha path poses supplied',
                 depth_units='DA3 depth and extrinsics together; no Gaussian scale conversion',
                 camera_centers=centers.tolist(),
                 max_camera_center_distance=float(np.linalg.norm(centers-centers[0],axis=1).max()))
    with open(work_dir/'da3_export.json','w',encoding='utf-8') as file:
        json.dump(stats,file,indent=2)
    return stats
